# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Single-node peer addressing and narrow inline-assembly BF16 copies.

These helpers operate on caller-supplied peer tables. They do not bootstrap
a transport; an internode backend must provide its own protocol."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _peer_fp8(table, pe):
    return tl.load(table + pe).to(tl.pointer_type(tl.float8e4nv))


@triton.jit
def _peer_i32(table, pe):
    return tl.load(table + pe).to(tl.pointer_type(tl.int32))


@triton.jit
def _peer_f32(table, pe):
    return tl.load(table + pe).to(tl.pointer_type(tl.float32))


@triton.jit
def _peer_bf16(table, pe):
    return tl.load(table + pe).to(tl.pointer_type(tl.bfloat16))


@triton.jit
def _copy_bf16x8_pair(source0, destination0, live0, source1, destination1, live1):
    """Prefetch two independently masked 16-byte spans before one wait.

    Each lane issues both reads before waiting for data, then writes both peers.
    The caller retains the CTA slab-reuse barrier and final rank completion fence.
    This batches outstanding memory requests; it is not a DMA copy operation.
    """
    tl.inline_asm_elementwise(
        """
        v_cmp_ne_u32_e32 vcc, 0, $3
        s_and_saveexec_b64 s[60:61], vcc
        global_load_dwordx4 v[112:115], $1, off
        s_mov_b64 exec, s[60:61]
        v_cmp_ne_u32_e32 vcc, 0, $6
        s_and_saveexec_b64 s[60:61], vcc
        global_load_dwordx4 v[116:119], $4, off
        s_mov_b64 exec, s[60:61]
        s_waitcnt vmcnt(0)
        v_cmp_ne_u32_e32 vcc, 0, $3
        s_and_saveexec_b64 s[60:61], vcc
        global_store_dwordx4 $2, v[112:115], off
        s_mov_b64 exec, s[60:61]
        v_cmp_ne_u32_e32 vcc, 0, $6
        s_and_saveexec_b64 s[60:61], vcc
        global_store_dwordx4 $5, v[116:119], off
        s_mov_b64 exec, s[60:61]
        v_mov_b32 $0, 0
        """,
        "=v,v,v,v,v,v,v,~{v112},~{v113},~{v114},~{v115},"
        "~{v116},~{v117},~{v118},~{v119},~{s60},~{s61},~{vcc},~{scc},~{memory}",
        [
            source0,
            destination0,
            live0.to(tl.int32),
            source1,
            destination1,
            live1.to(tl.int32),
        ],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )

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

"""Expert-major route planning within the persistent kernel.

The driver owns clearing and phase barriers. These helpers only
count routes, build intervals, and publish route IDs; they never launch
a kernel, read device counts on the host, or initialize communication.
"""

import triton
import triton.language as tl

from .transport import _peer_i32


@triton.jit
def _count_expert_routes(
    expert_counts,
    ids_table,
    BLOCK_R: tl.constexpr,
    NTOK: tl.constexpr,
    TOPK: tl.constexpr,
    NPES: tl.constexpr,
    NCTA: tl.constexpr,
    EPR: tl.constexpr,
    MY_PE: tl.constexpr,
    NEXP: tl.constexpr,
    FIRST_CTA: tl.constexpr = 0,
):
    """Count valid global routes owned by this rank. The driver clears counts first."""
    pid = tl.program_id(0)
    rlane = tl.arange(0, BLOCK_R)
    routes_per_rank = NTOK * TOPK
    total_routes = NPES * routes_per_rank
    route0 = (pid - FIRST_CTA) * BLOCK_R
    route_stride = NCTA * BLOCK_R
    while route0 < total_routes:
        gid = route0 + rlane
        live = gid < total_routes
        source_rank = gid // routes_per_rank
        local_route = gid - source_rank * routes_per_rank
        safe_source_rank = tl.where(live, source_rank, 0)
        expert = tl.load(
            _peer_i32(ids_table, safe_source_rank) + local_route,
            mask=live,
            other=-1,
        )
        owner_rank = expert // EPR
        local_expert = expert - owner_rank * EPR
        owned = live & (expert >= 0) & (expert < NEXP) & (owner_rank == MY_PE)
        tl.atomic_add(
            expert_counts + tl.where(owned, local_expert, 0),
            1,
            mask=owned,
            sem="relaxed",
            scope="gpu",
        )
        route0 += route_stride


@triton.jit
def _build_expert_intervals(
    expert_offsets,
    expert_counts,
    compute_bases,
    compute_block_offsets,
    compute_block_experts,
    EPR: tl.constexpr,
):
    """Build compact route offsets, M16 compute bases, and M256 task ownership."""
    pid = tl.program_id(0)
    if pid == 0:
        route_prefix = tl.full((), 0, tl.int32)
        compute_prefix = tl.full((), 0, tl.int32)
        compute_blocks = tl.full((), 0, tl.int32)
        for expert in tl.range(0, EPR):
            count = tl.load(expert_counts + expert)
            tl.store(expert_offsets + expert, route_prefix)
            tl.store(compute_bases + expert, compute_prefix)
            tl.store(compute_block_offsets + expert, compute_blocks)
            blocks = (count + 255) // 256
            block = 0
            while block < blocks:
                tl.store(compute_block_experts + compute_blocks + block, expert)
                block += 1
            compute_prefix += (count + 15) // 16 * 16
            compute_blocks += blocks
            route_prefix += count
        tl.store(expert_offsets + EPR, route_prefix)
        tl.store(compute_bases + EPR, compute_prefix)
        tl.store(compute_block_offsets + EPR, compute_blocks)


@triton.jit
def _fill_expert_routes(
    expert_write_offsets,
    route_queue,
    ids_table,
    expert_offsets,
    BLOCK_R: tl.constexpr,
    NTOK: tl.constexpr,
    TOPK: tl.constexpr,
    NPES: tl.constexpr,
    NCTA: tl.constexpr,
    EPR: tl.constexpr,
    MY_PE: tl.constexpr,
    NEXP: tl.constexpr,
):
    """Fill expert-major route IDs.

    Atomic slots do not promise stable order within an expert. Each gid preserves
    source rank/token/TopK slot so output ownership does not depend on that order."""
    pid = tl.program_id(0)
    rlane = tl.arange(0, BLOCK_R)
    routes_per_rank = NTOK * TOPK
    total_routes = NPES * routes_per_rank
    route_stride = NCTA * BLOCK_R
    route0 = pid * BLOCK_R
    while route0 < total_routes:
        gid = route0 + rlane
        live = gid < total_routes
        source_rank = gid // routes_per_rank
        local_route = gid - source_rank * routes_per_rank
        safe_source_rank = tl.where(live, source_rank, 0)
        expert = tl.load(
            _peer_i32(ids_table, safe_source_rank) + local_route,
            mask=live,
            other=-1,
        )
        owner_rank = expert // EPR
        local_expert = expert - owner_rank * EPR
        owned = live & (expert >= 0) & (expert < NEXP) & (owner_rank == MY_PE)
        safe_expert = tl.where(owned, local_expert, 0)
        slot = tl.atomic_add(
            expert_write_offsets + safe_expert,
            1,
            mask=owned,
            sem="relaxed",
            scope="gpu",
        )
        safe_slot = tl.where(owned, slot, 0)
        destination = tl.load(expert_offsets + safe_expert) + safe_slot
        tl.store(route_queue + destination, gid, mask=owned)
        route0 += route_stride

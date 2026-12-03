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

"""Activation preparation for the persistent FP8 MoE.

Q1 gathers already quantized token-cache rows into expert-aligned K16 storage.
Q2 reduces full-row amax and quantizes compact activations into W2 storage.
The driver owns all grid barriers; these helpers never launch separate kernels.
"""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _quantize_q2_tile(activation_values, amax):
    """Quantize with the rounded scale reciprocal used by fused SwiGLU."""
    inverse_scale = 1.0 / (amax / 448.0)
    scaled_values = activation_values * inverse_scale
    return tl.maximum(-448.0, tl.minimum(448.0, scaled_values)).to(tl.float8e4nv)


@triton.jit
def _find_expert_for_row(compute_bases, row, EPR: tl.constexpr):
    """Find the expert owning a row in the 16-aligned compute space.

    Upper bound is required because empty experts share a base. The caller
    must pass row < compute_bases[EPR]; inactive Q2 rows are clamped first.
    """
    low = tl.full(row.shape, 0, tl.int32)
    high = tl.full(row.shape, EPR, tl.int32)
    search_step = triton.next_power_of_2(EPR)
    while search_step > 0:
        middle = (low + high) // 2
        right = row >= tl.load(compute_bases + middle + 1)
        low = tl.where(right, middle + 1, low)
        high = tl.where(right, high, middle)
        search_step //= 2
    return low


@triton.jit
def _prepare_q1(
    compute_bases,
    expert_counts,
    route_queue,
    gathered_qscale,
    a1q_scale,
    a1q,
    expert_offsets,
    gathered_q,
    NCTA: tl.constexpr,
    EPR: tl.constexpr,
    TOPK: tl.constexpr,
    HIDDEN: tl.constexpr,
):
    """Gather FP8 bytes/scales into K16 with the caller's queue/Q1 barriers."""
    BLOCK_K: tl.constexpr = 512
    row_tiles = tl.load(compute_bases + EPR) // 16
    col_splits = tl.minimum(
        (HIDDEN + BLOCK_K - 1) // BLOCK_K,
        (NCTA * 2 + tl.maximum(row_tiles, 1) - 1) // tl.maximum(row_tiles, 1),
    )
    num_tasks = row_tiles * col_splits
    row_offsets = tl.arange(0, 16)
    col_offsets = tl.arange(0, BLOCK_K)
    task = tl.program_id(0)
    while task < num_tasks:
        row_start = (task // col_splits) * 16
        col_start = (task % col_splits) * BLOCK_K
        expert = _find_expert_for_row(compute_bases, row_start, EPR)
        compute_rows = row_start + row_offsets
        expert_rows = row_start - tl.load(compute_bases + expert) + row_offsets
        route_rows = tl.load(expert_offsets + expert) + expert_rows
        row_live = expert_rows < tl.load(expert_counts + expert)
        token_ids = tl.load(route_queue + route_rows, row_live, other=0) // TOPK
        if col_start == 0:
            tl.store(
                a1q_scale + compute_rows,
                tl.load(gathered_qscale + token_ids, row_live, other=0.0),
                row_live,
            )
        for col_base in tl.range(col_start, HIDDEN, col_splits * BLOCK_K):
            cols = col_base + col_offsets
            tile_live = row_live[:, None] & (cols[None, :] < HIDDEN)
            payload = tl.load(
                gathered_q + token_ids[:, None].to(tl.int64) * HIDDEN + cols[None, :],
                tile_live,
                other=0.0,
            )
            output_offsets = (
                (compute_rows[:, None].to(tl.int64) // 16) * (HIDDEN * 16)
                + (cols[None, :] // 64) * 1024
                + ((cols[None, :] % 64) // 16) * 256
                + (compute_rows[:, None] % 16) * 16
                + cols[None, :] % 16
            )
            tl.store(
                a1q + tl.max_contiguous(output_offsets, (1, 16)), payload, tile_live
            )
        task += NCTA


@triton.jit
def _quantize_q2(
    compute_bases,
    a2q_scale,
    activation_amax_partials,
    a2q,
    expert_offsets,
    expert_counts,
    activation,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    AMAX_GROUPS_POW2: tl.constexpr,
    NCTA: tl.constexpr,
    NUM_COL_TILES: tl.constexpr,
    EPR: tl.constexpr,
    NUM_AMAX_GROUPS: tl.constexpr,
    INTER: tl.constexpr,
):
    """Reduce full-row activation amax and quantize directly into W2 input storage.

    FP8 intentionally reciprocates the rounded scale, unlike the input producer.
    Compute rows and compact activation rows are distinct address spaces."""
    pid = tl.program_id(0)
    row_offsets = tl.arange(0, BLOCK_M)
    col_offsets = tl.arange(0, BLOCK_N)
    a2_task = pid
    amax_group_ids = tl.arange(0, AMAX_GROUPS_POW2)
    num_compute_rows = tl.load(compute_bases + EPR)
    num_a2_tasks = (num_compute_rows + BLOCK_M - 1) // BLOCK_M
    while a2_task < num_a2_tasks:
        compute_rows = a2_task * BLOCK_M + row_offsets
        # The inactive final rows still need a valid lookup interval.
        search_rows = tl.minimum(compute_rows, num_compute_rows - 1)
        expert = _find_expert_for_row(compute_bases, search_rows, EPR)
        expert_rows = compute_rows - tl.load(compute_bases + expert)
        route_rows = tl.load(expert_offsets + expert) + expert_rows
        row_live = (compute_rows < num_compute_rows) & (
            expert_rows < tl.load(expert_counts + expert)
        )
        partial_amax = tl.load(
            activation_amax_partials
            + route_rows[:, None] * NUM_AMAX_GROUPS
            + amax_group_ids[None, :],
            mask=row_live[:, None] & (amax_group_ids[None, :] < NUM_AMAX_GROUPS),
            other=0.0,
        )
        full_amax = tl.max(partial_amax, axis=1)
        full_amax = tl.maximum(full_amax, 0.001953125)
        scale = full_amax / 448.0
        tl.store(a2q_scale + compute_rows, scale, mask=row_live)
        for col_tile in tl.range(0, NUM_COL_TILES):
            cols = col_tile * BLOCK_N + col_offsets
            activation_values = tl.load(
                activation + route_rows[:, None] * INTER + cols[None, :],
                mask=row_live[:, None],
                other=0.0,
            ).to(tl.float32)
            quantized_values = _quantize_q2_tile(activation_values, full_amax[:, None])
            output_offsets = (
                (compute_rows[:, None].to(tl.int64) // 16) * (INTER * 16)
                + (cols[None, :] // 64) * 1024
                + ((cols[None, :] % 64) // 16) * 256
                + (compute_rows[:, None] % 16) * 16
                + cols[None, :] % 16
            )
            # Each row owns contiguous aligned K16 bytes. State this
            # proven contract so the compiler can issue vector stores.
            output_offsets = tl.max_contiguous(output_offsets, (1, 16))
            tl.store(
                a2q + output_offsets,
                quantized_values,
                mask=row_live[:, None],
            )
        a2_task += NCTA

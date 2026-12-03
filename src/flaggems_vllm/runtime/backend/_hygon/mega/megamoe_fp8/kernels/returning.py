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

"""W2 return schedules and source-local combine for the persistent kernel.

Stripe storage uses rank-local global memory, not LDS. Cross-CTA and
cross-rank barriers stay in the driver; the stripe helper owns only its local
producer/reader barriers. No transport bootstrap or allocation occurs here.
"""

import triton
import triton.language as tl

from ..gemm import w2_tile
from .transport import _copy_bf16x8_pair, _peer_bf16


@triton.jit
def _return_w2_stripes(
    compute_block_offsets,
    compute_block_experts,
    partials_table,
    compute_bases,
    expert_offsets,
    a2q,
    a2q_scale,
    w2_packed,
    w2_scale,
    route_queue,
    return_buffer,
    expert_counts,
    NTOK: tl.constexpr,
    TOPK: tl.constexpr,
    RETURN_TILE_COLS: tl.constexpr,
    NCTA: tl.constexpr,
    EPR: tl.constexpr,
    HIDDEN: tl.constexpr,
    INTER: tl.constexpr,
    W2_BSIZE: tl.constexpr,
):
    """Compute and return CTA-owned W2 stripes, reusing one private global slab.

    The only barriers inside this helper are CTA-local: all producer waves finish
    before sending, and all readers finish before reusing the slab. The driver
    retains the final rank rendezvous before combine. FP8 returns unweighted BF16."""
    pid = tl.program_id(0)
    routes_per_rank = NTOK * TOPK
    num_m_tiles = tl.load(compute_block_offsets + EPR)
    num_coarse_stripes: tl.constexpr = (
        HIDDEN + RETURN_TILE_COLS - 1
    ) // RETURN_TILE_COLS
    # Keep at least two task waves when coarse stripes would leave
    # too few producers; the decision uses current device counts.
    stripe_cols = tl.where(
        num_m_tiles * num_coarse_stripes < NCTA * 2, 128, RETURN_TILE_COLS
    )
    num_stripes = (HIDDEN + stripe_cols - 1) // stripe_cols
    send_rows_per_group = 4096 // stripe_cols
    thread_ids = tl.arange(0, 512)
    send_row_offsets = thread_ids // (stripe_cols // 8)
    send_col_offsets = (thread_ids % (stripe_cols // 8)) * 8
    w2_task = pid
    w2_tasks = tl.load(compute_block_offsets + EPR) * num_stripes
    while w2_task < w2_tasks:
        block_id = w2_task // num_stripes
        stripe_col = (w2_task % num_stripes) * stripe_cols
        expert = tl.load(compute_block_experts + block_id)
        expert_block = block_id - tl.load(compute_block_offsets + expert)
        expert_row0 = expert_block * 256
        compute_row0 = tl.load(compute_bases + expert) + expert_row0
        route_row0 = tl.load(expert_offsets + expert) + expert_row0
        valid_rows = tl.minimum(256, tl.load(expert_counts + expert) - expert_row0)
        for stripe_tile in tl.range(0, stripe_cols // 128):
            col0 = stripe_col + stripe_tile * 128
            if col0 < HIDDEN:
                w2_tile(
                    a2q,
                    a2q_scale,
                    w2_packed,
                    w2_scale,
                    return_buffer,
                    compute_row0,
                    expert,
                    valid_rows,
                    col0,
                    HIDDEN,
                    INTER,
                    W2_BSIZE,
                    RETURN_TILE_COLS,
                    pid * 256,
                    stripe_tile * 128,
                )
        # Wait for this CTA's producer waves, without waiting for other
        # tiles/CTAs. This CTA is the sole writer/reader of its stripe.
        tl.debug_barrier()
        send_row0 = 0
        while send_row0 < valid_rows:
            send_rows = send_row0 + send_row_offsets
            send_mask = (send_rows < valid_rows) & (
                stripe_col + send_col_offsets < HIDDEN
            )
            global_route_ids = tl.load(
                route_queue + route_row0 + send_rows, send_rows < valid_rows, other=0
            )
            destination_ptr = _peer_bf16(
                partials_table, global_route_ids // routes_per_rank
            )
            source_routes = global_route_ids % routes_per_rank
            output_cols = stripe_col + send_col_offsets
            # Read two row groups before waiting. The second group has its own
            # mask, so short experts and the final odd group need no special path.
            next_send_rows = send_rows + send_rows_per_group
            next_send_mask = (next_send_rows < valid_rows) & (
                stripe_col + send_col_offsets < HIDDEN
            )
            next_global_route_ids = tl.load(
                route_queue + route_row0 + next_send_rows,
                next_send_rows < valid_rows,
                other=0,
            )
            next_destination_ptr = _peer_bf16(
                partials_table, next_global_route_ids // routes_per_rank
            )
            next_source_routes = next_global_route_ids % routes_per_rank
            _copy_bf16x8_pair(
                return_buffer
                + (pid * 256 + send_rows).to(tl.int64) * RETURN_TILE_COLS
                + send_col_offsets,
                destination_ptr + source_routes.to(tl.int64) * HIDDEN + output_cols,
                send_mask,
                return_buffer
                + (pid * 256 + next_send_rows).to(tl.int64) * RETURN_TILE_COLS
                + send_col_offsets,
                next_destination_ptr
                + next_source_routes.to(tl.int64) * HIDDEN
                + output_cols,
                next_send_mask,
            )
            send_row0 += send_rows_per_group * 2
        # Finish every wave reader before reusing this CTA slab.
        tl.debug_barrier()
        w2_task += NCTA


@triton.jit
def _combine_source_slots(
    final_output,
    ids_local,
    partials_local,
    route_weights_local,
    NCTA: tl.constexpr,
    HIDDEN: tl.constexpr,
    NTOK: tl.constexpr,
    TOPK: tl.constexpr,
    NEXP: tl.constexpr,
):
    """Combine source-local TopK slots in fixed FP32 order after rank completion.

    Multiply route weights after W2 BF16 rounding. Invalid routes are masked,
    so old partials are not read."""
    pid = tl.program_id(0)
    BLOCK_N: tl.constexpr = min(2048, triton.next_power_of_2(HIDDEN))
    num_col_tiles: tl.constexpr = (HIDDEN + BLOCK_N - 1) // BLOCK_N
    col_offsets = tl.arange(0, BLOCK_N)
    combine_task = pid
    while combine_task < NTOK * num_col_tiles:
        token = combine_task // num_col_tiles
        cols = (combine_task % num_col_tiles) * BLOCK_N + col_offsets
        column_live = cols < HIDDEN
        combined = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for slot in tl.static_range(0, TOPK):
            expert = tl.load(ids_local + token * TOPK + slot)
            partial = tl.load(
                partials_local + (token * TOPK + slot).to(tl.int64) * HIDDEN + cols,
                mask=column_live & (expert >= 0) & (expert < NEXP),
                other=0.0,
            )
            route_weight = tl.load(route_weights_local + token * TOPK + slot)
            combined += partial.to(tl.float32) * route_weight
        tl.store(
            final_output + token.to(tl.int64) * HIDDEN + cols,
            combined.to(tl.bfloat16),
            mask=column_live,
        )
        combine_task += NCTA

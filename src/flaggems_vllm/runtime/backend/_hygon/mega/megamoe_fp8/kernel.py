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

"""Persistent MoE stage order and cooperative phase barriers.

This driver owns the shared launch ABI, input publication, peer pull, projection
scheduling and every grid/rank rendezvous.
Routing, activation preparation, and return/combine bodies are inlined helpers.

Device stage order:
    publish -> pull -> route count/prefix/queue -> Q1 -> W13 -> Q2
            -> W2/return -> rank completion -> source combine

Local phase slots are an existing workspace ABI, not chronological labels:
0 input, 1 cache/reset, 2 counts, 3 metadata-ready, 4 route queue, 8 Q1, 5 W13,
6 Q2, 7 final completion.
CTA 0 publishes slot 3 without a grid arrival; other slots retain their barriers.
Keep synchronization calls here when moving stage bodies. Stripe-local barriers remain
with their sole producer/consumer in returning.py. No helper adds a launch.
"""

from __future__ import annotations

import triton
import triton.language as tl

from .gemm import w13_tile
from .kernels.prepare import _prepare_q1, _quantize_q2
from .kernels.returning import _combine_source_slots, _return_w2_stripes
from .kernels.routing import (
    _build_expert_intervals,
    _count_expert_routes,
    _fill_expert_routes,
)
from .kernels.synchronization import (
    _local_epoch_barrier,
    _metadata_epoch_ready,
    _rank_epoch_barrier,
)
from .kernels.transport import _peer_f32, _peer_fp8, _peer_i32


@triton.jit(do_not_specialize=["epoch"])
def hcu_megamoe(
    hidden_q,
    hidden_scale,
    topk_weights,
    topk_ids,
    w13_packed,
    w13_scale,
    w2_packed,
    w2_scale,
    final_output,
    q_local,
    qscale_local,
    ids_local,
    route_weights_local,
    partials_local,
    q_table,
    qscale_table,
    ids_table,
    partials_table,
    flag_table,
    expert_counts,
    expert_offsets,
    expert_write_offsets,
    route_queue,
    gathered_q,
    gathered_qscale,
    activation,
    activation_amax_partials,
    a2q,
    a2q_scale,
    phase_done,
    phase_released,
    rank_released,
    sync_status,
    compute_bases,
    compute_block_offsets,
    compute_block_experts,
    a1q,
    a1q_scale,
    return_buffer,
    epoch,
    MY_PE: tl.constexpr,
    NPES: tl.constexpr,
    NCTA: tl.constexpr,
    COMM_NCTA: tl.constexpr,
    NTOK: tl.constexpr,
    TOPK: tl.constexpr,
    NEXP: tl.constexpr,
    HIDDEN: tl.constexpr,
    INTER: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SYNC_MAX_SPINS: tl.constexpr,
    W2_BSIZE: tl.constexpr,
    W13_BSIZE: tl.constexpr,
    RETURN_TILE_COLS: tl.constexpr,
    INPUT_PUBLISHED: tl.constexpr,
):
    """Complete dynamic W8A8 MegaMoE forward in one per-rank launch."""

    # Derived dimensions belong to the kernel contract, not independent knobs.
    NPES_POW2: tl.constexpr = triton.next_power_of_2(NPES)
    NCTA_POW2: tl.constexpr = triton.next_power_of_2(NCTA)
    TOPK_POW2: tl.constexpr = triton.next_power_of_2(TOPK)
    EPR: tl.constexpr = NEXP // NPES
    NUM_COL_TILES: tl.constexpr = INTER // BLOCK_N
    NUM_AMAX_GROUPS: tl.constexpr = INTER // 64
    AMAX_GROUPS_POW2: tl.constexpr = triton.next_power_of_2(NUM_AMAX_GROUPS)

    tl.static_assert(
        (NPES == 2) or (NPES == 4) or (NPES == 8),
        "NPES must be 2, 4, or 8",
    )
    tl.static_assert(NEXP % NPES == 0, "experts must shard evenly")
    tl.static_assert(HIDDEN % BLOCK_Q == 0, "qA1 tile must divide H")
    tl.static_assert(
        (BLOCK_M == 16) or (BLOCK_M == 32) or (BLOCK_M == 64) or (BLOCK_M == 128),
        "Q2 row preparation tile must be >=16 and a multiple of 16",
    )
    tl.static_assert(
        (BLOCK_N == 32) or (BLOCK_N == 64) or (BLOCK_N == 128),
        "Q2 column preparation tile must be one of 32/64/128",
    )
    tl.static_assert(
        (BLOCK_Q == 16)
        or (BLOCK_Q == 32)
        or (BLOCK_Q == 64)
        or (BLOCK_Q == 128)
        or (BLOCK_Q == 256),
        "qA1 tile must be a supported power of two",
    )
    tl.static_assert(
        (BLOCK_R == 4)
        or (BLOCK_R == 8)
        or (BLOCK_R == 16)
        or (BLOCK_R == 32)
        or (BLOCK_R == 64)
        or (BLOCK_R == 128),
        "route tile must be a supported power of two",
    )

    pid = tl.program_id(0)

    # Input publication: copy only when a same-stream producer has not already
    # filled the symmetric payload. Both entry modes still need the rank fence.
    rlane = tl.arange(0, BLOCK_R)
    qcols = tl.arange(0, BLOCK_Q)
    if not INPUT_PUBLISHED:
        token0 = pid * BLOCK_R
        token_stride = NCTA * BLOCK_R
        topk_col = tl.arange(0, TOPK_POW2)
        while token0 < NTOK:
            tokens = token0 + rlane
            token_live = tokens < NTOK
            scale = tl.load(
                hidden_scale + tokens,
                mask=token_live,
                other=0.0,
            ).to(tl.float32)
            tl.store(qscale_local + tokens, scale, mask=token_live)
            for h0 in tl.range(0, HIDDEN, BLOCK_Q):
                hcols = h0 + qcols
                q = tl.load(
                    hidden_q + tokens[:, None] * HIDDEN + hcols[None, :],
                    mask=token_live[:, None],
                    other=0.0,
                )
                tl.store(
                    q_local + tokens[:, None] * HIDDEN + hcols[None, :],
                    q,
                    mask=token_live[:, None],
                )
            tk_mask = token_live[:, None] & (topk_col[None, :] < TOPK)
            ids = tl.load(
                topk_ids + tokens[:, None] * TOPK + topk_col[None, :],
                mask=tk_mask,
                other=-1,
            ).to(tl.int32)
            weights = tl.load(
                topk_weights + tokens[:, None] * TOPK + topk_col[None, :],
                mask=tk_mask,
                other=0.0,
            ).to(tl.float32)
            tl.store(
                ids_local + tokens[:, None] * TOPK + topk_col[None, :],
                ids,
                mask=tk_mask,
            )
            tl.store(
                route_weights_local + tokens[:, None] * TOPK + topk_col[None, :],
                weights,
                mask=tk_mask,
            )
            token0 += token_stride

    OVERLAP_DISPATCH_COUNTS: tl.constexpr = 2 * COMM_NCTA <= NCTA
    if OVERLAP_DISPATCH_COUNTS:
        eidx = pid
        while eidx < EPR:
            tl.store(expert_counts + eidx, 0)
            eidx += NCTA

    sync_ok = _rank_epoch_barrier(
        flag_table,
        phase_done,
        phase_released,
        rank_released,
        sync_status,
        epoch,
        0,
        0,
        MY_PE,
        NPES,
        NPES_POW2,
        NCTA,
        NCTA_POW2,
        SYNC_MAX_SPINS,
    )
    if not sync_ok:
        return

    # Dispatch uses COMM_NCTA readers in total, capped by the CU count.
    # All CTAs still join the phase barriers. Cache each demanded token once
    # per consuming rank at source_rank * NTOK + source_token.
    global_tokens = NPES * NTOK
    if COMM_NCTA < NCTA:
        global_token0 = tl.where(pid < COMM_NCTA, pid * BLOCK_R, global_tokens)
    else:
        global_token0 = pid * BLOCK_R
    global_token_stride = COMM_NCTA * BLOCK_R
    while global_token0 < global_tokens:
        global_token = global_token0 + rlane
        token_live = global_token < global_tokens
        shifted_token = global_token + MY_PE * NTOK
        global_token = tl.where(
            shifted_token < global_tokens, shifted_token, shifted_token - global_tokens
        )
        source_rank = global_token // NTOK
        source_token = global_token - source_rank * NTOK
        safe_source_rank = tl.where(token_live, source_rank, 0)
        # Rank demand deduplicates payload reads across all local expert
        # hits. Sparse cache entries remain uninitialized and are never
        # consumed by route-local Q1 preparation.
        route_slots = tl.arange(0, TOPK_POW2)
        source_ids = _peer_i32(ids_table, safe_source_rank)
        token_ids = tl.load(
            source_ids[:, None] + source_token[:, None] * TOPK + route_slots[None, :],
            token_live[:, None] & (route_slots[None, :] < TOPK),
            other=-1,
        )
        hit = (token_ids >= MY_PE * EPR) & (token_ids < (MY_PE + 1) * EPR)
        payload_live = token_live & (tl.sum(hit.to(tl.int32), 1) > 0)
        source_q = _peer_fp8(q_table, safe_source_rank)
        source_scale = _peer_f32(qscale_table, safe_source_rank)
        tl.store(
            gathered_qscale + global_token,
            tl.load(source_scale + source_token, mask=payload_live, other=0.0),
            mask=payload_live,
        )
        for h0 in tl.range(0, HIDDEN, BLOCK_Q):
            hcols = h0 + qcols
            cached_q = tl.load(
                source_q[:, None] + source_token[:, None] * HIDDEN + hcols[None, :],
                mask=payload_live[:, None],
                other=0.0,
            )
            tl.store(
                gathered_q + global_token[:, None] * HIDDEN + hcols[None, :],
                cached_q,
                mask=payload_live[:, None],
            )
        global_token0 += global_token_stride

    if OVERLAP_DISPATCH_COUNTS:
        if pid >= COMM_NCTA:
            _count_expert_routes(
                expert_counts,
                ids_table,
                BLOCK_R,
                NTOK,
                TOPK,
                NPES,
                NCTA - COMM_NCTA,
                EPR,
                MY_PE,
                NEXP,
                COMM_NCTA,
            )

    eidx = pid
    while eidx < EPR:
        if not OVERLAP_DISPATCH_COUNTS:
            tl.store(expert_counts + eidx, 0)
        tl.store(expert_write_offsets + eidx, 0)
        eidx += NCTA
    sync_ok = _local_epoch_barrier(
        phase_done,
        phase_released,
        sync_status,
        epoch,
        1,
        NCTA,
        NCTA_POW2,
        SYNC_MAX_SPINS,
    )
    if not sync_ok:
        return

    # Route planning pass 1: counts; inputs stay in source-token order.
    if not OVERLAP_DISPATCH_COUNTS:
        _count_expert_routes(
            expert_counts,
            ids_table,
            BLOCK_R,
            NTOK,
            TOPK,
            NPES,
            NCTA,
            EPR,
            MY_PE,
            NEXP,
        )

        sync_ok = _local_epoch_barrier(
            phase_done,
            phase_released,
            sync_status,
            epoch,
            2,
            NCTA,
            NCTA_POW2,
            SYNC_MAX_SPINS,
        )
        if not sync_ok:
            return
    # Route planning pass 2: compact route intervals and aligned compute bases.
    _build_expert_intervals(
        expert_offsets,
        expert_counts,
        compute_bases,
        compute_block_offsets,
        compute_block_experts,
        EPR,
    )
    # Only CTA 0 produces these intervals: consumers need its ready epoch,
    # not a second arrival handshake from every CTA.
    sync_ok = _metadata_epoch_ready(
        phase_released,
        sync_status,
        epoch,
        SYNC_MAX_SPINS,
    )
    if not sync_ok:
        return

    # Route planning pass 3: publish source route IDs by expert. Barriers delimit each pass.
    _fill_expert_routes(
        expert_write_offsets,
        route_queue,
        ids_table,
        expert_offsets,
        BLOCK_R,
        NTOK,
        TOPK,
        NPES,
        NCTA,
        EPR,
        MY_PE,
        NEXP,
    )

    sync_ok = _local_epoch_barrier(
        phase_done,
        phase_released,
        sync_status,
        epoch,
        4,
        NCTA,
        NCTA_POW2,
        SYNC_MAX_SPINS,
    )
    if not sync_ok:
        return
    _prepare_q1(
        compute_bases,
        expert_counts,
        route_queue,
        gathered_qscale,
        a1q_scale,
        a1q,
        expert_offsets,
        gathered_q,
        NCTA,
        EPR,
        TOPK,
        HIDDEN,
    )
    sync_ok = _local_epoch_barrier(
        phase_done,
        phase_released,
        sync_status,
        epoch,
        8,
        NCTA,
        NCTA_POW2,
        SYNC_MAX_SPINS,
    )
    if not sync_ok:
        return

    # W13: native gate/up projection and fused SwiGLU.
    w13_task = pid
    w13_n_tiles: tl.constexpr = (2 * INTER) // 128
    w13_tasks = tl.load(compute_block_offsets + EPR) * w13_n_tiles
    while w13_task < w13_tasks:
        block_id = w13_task // w13_n_tiles
        n0 = (w13_task % w13_n_tiles) * 128
        expert = tl.load(compute_block_experts + block_id)
        expert_block = block_id - tl.load(compute_block_offsets + expert)
        expert_row0 = expert_block * 256
        compute_row0 = tl.load(compute_bases + expert) + expert_row0
        route_row0 = tl.load(expert_offsets + expert) + expert_row0
        valid_rows = tl.minimum(256, tl.load(expert_counts + expert) - expert_row0)
        w13_tile(
            a1q,
            a1q_scale,
            w13_packed,
            w13_scale,
            activation,
            activation_amax_partials,
            compute_row0,
            route_row0,
            expert,
            valid_rows,
            n0,
            2 * INTER,
            HIDDEN,
            W13_BSIZE,
        )
        w13_task += NCTA

    sync_ok = _local_epoch_barrier(
        phase_done,
        phase_released,
        sync_status,
        epoch,
        5,
        NCTA,
        NCTA_POW2,
        SYNC_MAX_SPINS,
    )
    if not sync_ok:
        return

    # Q2: full-row activation scale and direct quantized W2 layout.
    _quantize_q2(
        compute_bases,
        a2q_scale,
        activation_amax_partials,
        a2q,
        expert_offsets,
        expert_counts,
        activation,
        BLOCK_M,
        BLOCK_N,
        AMAX_GROUPS_POW2,
        NCTA,
        NUM_COL_TILES,
        EPR,
        NUM_AMAX_GROUPS,
        INTER,
    )

    sync_ok = _local_epoch_barrier(
        phase_done,
        phase_released,
        sync_status,
        epoch,
        6,
        NCTA,
        NCTA_POW2,
        SYNC_MAX_SPINS,
    )
    if not sync_ok:
        return

    # Return unweighted BF16; apply route weights at source combine.
    _return_w2_stripes(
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
        NTOK,
        TOPK,
        RETURN_TILE_COLS,
        NCTA,
        EPR,
        HIDDEN,
        INTER,
        W2_BSIZE,
    )

    sync_ok = _rank_epoch_barrier(
        flag_table,
        phase_done,
        phase_released,
        rank_released,
        sync_status,
        epoch,
        7,
        1,
        MY_PE,
        NPES,
        NPES_POW2,
        NCTA,
        NCTA_POW2,
        SYNC_MAX_SPINS,
    )
    if not sync_ok:
        return

    _combine_source_slots(
        final_output,
        ids_local,
        partials_local,
        route_weights_local,
        NCTA,
        HIDDEN,
        NTOK,
        TOPK,
        NEXP,
    )


__all__ = ["hcu_megamoe"]

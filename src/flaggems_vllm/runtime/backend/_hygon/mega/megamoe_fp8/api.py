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

"""Asynchronous MegaMoE launch over caller-owned, already prepared tensors.

No allocation, transport initialization, weight packing, or hidden CPU count
readback occurs in the forward path. Reuse is serial on one stream; every rank
must invoke collectives in the same order. Graph replay is unsupported."""

from __future__ import annotations

import torch

from . import kernel as _kernel
from .context import (
    _MAX_SAFE_EPOCH,
    MegaMoEContext,
    MegaMoETileConfig,
    MegaMoETlePlan,
    default_tile_config,
    padded_row_capacity,
)
from .gemm import MegaMoEWeights, get_num_compute_units, prepare_tle_weights
from .validation import _validate_static_contract, _validate_tensors


def megamoe_fp8(
    input_fp8: torch.Tensor,
    input_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    weights: MegaMoEWeights,
    context: MegaMoEContext,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch one asynchronous distributed W8A8 SwiGLU MegaMoE forward.

    Inputs are prequantized E4M3FN ``[T,H]`` with contiguous FP32 scales
    ``[T,1]``. Routes are INT64 (INT32 with input_published=True) and
    weights are FP32 ``[T,top_k]``. Expert IDs
    use contiguous global sharding; callers must supply values in
    ``[-1,num_experts)`` where ``-1`` drops a route. The returned/output tensor
    is BF16 ``[T,H]``. ``output=None`` selects the caller-owned
    ``context.output`` and never allocates memory.

    Every rank must invoke this function in the same order. The call enqueues
    exactly one kernel launch and returns asynchronously. Graph capture and
    replay are unsupported; reuse is serial on one stream only. The launch is
    guarded to the input tensor's Hygon device and restores the caller's
    current device afterward. Call ``context.raise_if_sync_failed()`` at a
    quiescent health-check boundary before consuming results when collective
    timeout detection is required; all ranks should check at the same point.
    """

    if (
        not isinstance(input_fp8, torch.Tensor)
        or input_fp8.dtype != torch.float8_e4m3fn
    ):
        raise TypeError("megamoe_fp8 requires E4M3FN input")
    if not isinstance(context, MegaMoEContext):
        raise TypeError("context must be MegaMoEContext")
    result = context.output if output is None else output
    _validate_static_contract(context)
    _validate_tensors(
        input_fp8,
        input_scales,
        topk_ids,
        topk_weights,
        weights,
        context,
        result,
    )
    with context.lock, torch.cuda.device(input_fp8.device):
        # The current DTK cooperative launch executes during capture without
        # recording a graph node. Reject it before advancing the host epoch:
        # replay would otherwise reuse stale synchronization flags and output.
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "MegaMoE graph capture is unsupported; keep the MoE operation "
                "outside piecewise graphs"
            )
        if context._poisoned:
            raise RuntimeError("MegaMoE context is poisoned and cannot be reused")
        if context.epoch >= _MAX_SAFE_EPOCH:
            raise RuntimeError("context epoch space is exhausted")
        epoch = context.epoch + 1
        context.epoch = epoch

        tile = context.tile
        dispatch_ncta = min(context.ncta, get_num_compute_units(input_fp8.device.index))
        w2_data = weights.w2.data
        w13_data = weights.w13.data
        w13_scales = weights.w13.scales
        plan = context.tle_plan
        try:
            _kernel.hcu_megamoe[(context.ncta,)](
                input_fp8,
                input_scales,
                topk_weights,
                topk_ids,
                w13_data,
                w13_scales,
                w2_data,
                weights.w2.scales,
                result,
                context.q_local,
                context.qscale_local,
                context.ids_local,
                context.route_weights_local,
                context.partials_local,
                context.q_table,
                context.qscale_table,
                context.ids_table,
                context.partials_table,
                context.flag_table,
                context.expert_counts,
                context.expert_offsets,
                context.expert_write_offsets,
                context.route_queue,
                context.gathered_q,
                context.gathered_qscale,
                context.activation,
                context.activation_amax_partials,
                context.a2q,
                context.a2q_scale,
                context.phase_done,
                context.phase_released,
                context.rank_released,
                context.sync_status,
                plan.compute_bases,
                plan.block_offsets,
                plan.block_experts,
                plan.a1q,
                plan.a1q_scale,
                plan.return_buffer,
                epoch,
                MY_PE=context.rank,
                NPES=context.world_size,
                NCTA=context.ncta,
                COMM_NCTA=dispatch_ncta,
                NTOK=context.tokens_per_rank,
                TOPK=context.top_k,
                NEXP=context.num_experts,
                HIDDEN=context.hidden_size,
                INTER=context.intermediate_size,
                BLOCK_Q=tile.block_q,
                BLOCK_R=tile.block_r,
                BLOCK_M=tile.block_m,
                BLOCK_N=tile.block_n,
                SYNC_MAX_SPINS=context.sync_max_spins,
                W2_BSIZE=w2_data.numel(),
                W13_BSIZE=w13_data.numel(),
                RETURN_TILE_COLS=plan.return_tile_cols,
                INPUT_PUBLISHED=context.input_published,
                launch_cooperative_grid=True,
                num_warps=tile.num_warps,
                # Bound the HIP tile's register budget for cooperative residency.
                waves_per_eu=4,
            )
        except Exception:
            context._poisoned = True
            raise
    return result


__all__ = [
    "MegaMoETlePlan",
    "prepare_tle_weights",
    "padded_row_capacity",
    "MegaMoEContext",
    "MegaMoETileConfig",
    "MegaMoEWeights",
    "default_tile_config",
    "megamoe_fp8",
]

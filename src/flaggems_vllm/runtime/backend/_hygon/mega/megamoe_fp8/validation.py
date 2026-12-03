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

"""Host-side contract checks performed before epoch mutation or kernel enqueue."""

from __future__ import annotations

import torch

from .context import (
    _BLOCK_M_CHOICES,
    _BLOCK_N_CHOICES,
    _BLOCK_Q_CHOICES,
    _BLOCK_R_CHOICES,
    _MAX_SAFE_EPOCH,
    _NUM_WARPS_CHOICES,
    MegaMoEContext,
    MegaMoETileConfig,
    MegaMoETlePlan,
    _require_positive_int,
)
from .gemm import ExpertWeight, MegaMoEWeights
from .layout import WorkspaceLayout


def _require_tensor(
    tensor: object,
    name: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")
    if tensor.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _validate_static_contract(context: MegaMoEContext) -> None:
    for name in (
        "world_size",
        "tokens_per_rank",
        "hidden_size",
        "intermediate_size",
        "num_experts",
        "top_k",
        "ncta",
        "sync_max_spins",
    ):
        _require_positive_int(getattr(context, name), name)
    if isinstance(context.rank, bool) or not isinstance(context.rank, int):
        raise TypeError("rank must be an integer")
    if context.world_size not in (2, 4, 8):
        raise ValueError("world_size must be one of 2, 4, or 8")
    if not 0 <= context.rank < context.world_size:
        raise ValueError("rank must be in [0, world_size)")
    if context.num_experts % context.world_size:
        raise ValueError("contiguous expert shards must have equal size")
    if context.top_k > context.num_experts:
        raise ValueError("top_k cannot exceed num_experts")
    if not isinstance(context.architecture, str):
        raise TypeError("architecture must be a string")
    architecture = context.architecture.split(":", 1)[0]
    if architecture != "gfx938":
        raise NotImplementedError("native FP8 MegaMoE requires gfx938")
    if not isinstance(context.tile, MegaMoETileConfig):
        raise TypeError("tile must be MegaMoETileConfig")

    tile_choices = {
        "block_m": _BLOCK_M_CHOICES,
        "block_n": _BLOCK_N_CHOICES,
        "block_q": _BLOCK_Q_CHOICES,
        "block_r": _BLOCK_R_CHOICES,
        "num_warps": _NUM_WARPS_CHOICES,
    }
    for name, choices in tile_choices.items():
        value = getattr(context.tile, name)
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value not in choices
        ):
            raise ValueError(f"tile.{name} must be one of {choices}")

    hidden = context.hidden_size
    intermediate = context.intermediate_size
    if hidden % 256 or intermediate % 128:
        raise ValueError("native FP8 requires H%256=0 and I%128=0")
    if hidden % context.tile.block_q:
        raise ValueError("tile.block_q must divide hidden_size")
    if intermediate % context.tile.block_n:
        raise ValueError("tile.block_n must divide intermediate_size")
    if not isinstance(context.tle_plan, MegaMoETlePlan):
        raise TypeError("tle_plan must be MegaMoETlePlan")
    if not isinstance(context.input_published, bool):
        raise TypeError("input_published must be bool")
    if isinstance(context.epoch, bool) or not isinstance(context.epoch, int):
        raise TypeError("epoch must be an integer")
    if context.epoch < 0 or context.epoch >= _MAX_SAFE_EPOCH:
        raise RuntimeError("context epoch space is exhausted")
    if not hasattr(context.lock, "__enter__") or not hasattr(context.lock, "__exit__"):
        raise TypeError("context.lock must be a context-manager lock")


def _validate_tensors(
    input_fp8: torch.Tensor,
    input_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    weights: MegaMoEWeights,
    context: MegaMoEContext,
    output: torch.Tensor,
) -> None:
    if not isinstance(input_fp8, torch.Tensor):
        raise TypeError("input_fp8 must be a torch.Tensor")
    quant_dtype = torch.float8_e4m3fn
    if input_fp8.dtype != quant_dtype:
        raise TypeError("input must be E4M3FN")
    device = input_fp8.device
    if device.type != "cuda":
        raise ValueError("all tensors must reside on a CUDA-alike Hygon device")

    tokens = context.tokens_per_rank
    hidden = context.hidden_size
    intermediate = context.intermediate_size
    top_k = context.top_k
    experts_per_rank = context.num_experts // context.world_size

    _require_tensor(input_fp8, "input_fp8", (tokens, hidden), quant_dtype, device)
    _require_tensor(input_scales, "input_scales", (tokens, 1), torch.float32, device)
    _require_tensor(
        topk_ids,
        "topk_ids",
        (tokens, top_k),
        torch.int32 if context.input_published else torch.int64,
        device,
    )
    _require_tensor(
        topk_weights, "topk_weights", (tokens, top_k), torch.float32, device
    )
    _require_tensor(output, "output", (tokens, hidden), torch.bfloat16, device)

    if context.input_published:
        # Skipping phase0 is valid only for the exact published payload views.
        # Pointer checks include storage offset; never infer alias from shape.
        for actual, expected, name in (
            (input_fp8, context.q_local, "input_fp8"),
            (input_scales, context.qscale_local, "input_scales"),
            (topk_ids, context.ids_local, "topk_ids"),
            (topk_weights, context.route_weights_local, "topk_weights"),
        ):
            if actual.data_ptr() != expected.data_ptr():
                raise ValueError(name + " must alias the published symmetric payload")
    if not isinstance(weights, MegaMoEWeights):
        raise TypeError("weights must be MegaMoEWeights")
    for name, weight, shape, gate_up, grouped in (
        (
            "w13",
            weights.w13,
            (experts_per_rank, hidden, 2 * intermediate),
            True,
            False,
        ),
        (
            "w2",
            weights.w2,
            (experts_per_rank, intermediate, hidden),
            False,
            True,
        ),
    ):
        if not isinstance(weight, ExpertWeight):
            raise TypeError(f"{name} must be ExpertWeight")
        if weight.data.dtype != quant_dtype:
            raise TypeError(f"{name} must contain E4M3FN weights")
        if (weight.experts, weight.k, weight.n) != shape:
            raise ValueError(f"{name} dimensions do not match context")
        if (
            weight.gate_up != gate_up
            or weight.column_grouped != grouped
            or weight.data.device != device
        ):
            raise ValueError(f"{name} layout/device does not match its projection")
        _require_tensor(
            weight.scales,
            f"weights.{name}.scales",
            (experts_per_rank, shape[2]),
            torch.float32,
            device,
        )

    tile_cols = context.tle_plan.return_tile_cols
    if (
        isinstance(tile_cols, bool)
        or not isinstance(tile_cols, int)
        or tile_cols not in (512, 1024, 2048)
    ):
        raise ValueError("return_tile_cols must be 512, 1024, or 2048")

    layout = WorkspaceLayout.from_context(context)
    for name, shape, dtype, table in layout.symmetric_specs():
        _require_tensor(getattr(context, name), "context." + name, shape, dtype, device)
        if table is not None:
            _require_tensor(
                getattr(context, table),
                "context." + table,
                (context.world_size,),
                torch.int64,
                device,
            )

    for name, shape, dtype in layout.plan_specs():
        _require_tensor(
            getattr(context.tle_plan, name),
            "context.tle_plan." + name,
            shape,
            dtype,
            device,
        )
    for name, shape, dtype in layout.scratch_specs():
        _require_tensor(getattr(context, name), "context." + name, shape, dtype, device)

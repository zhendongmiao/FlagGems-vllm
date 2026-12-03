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

"""FP8 expert weights and TLE-Raw bindings for the shared HIP GEMM.

Prepare rank-local W13/W2 weights once. Each projection binding embeds a
CTA-wide HIP device function using 16 KiB of LDS reserved by its Triton wrapper.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.experimental.tle.language as tle
import triton.experimental.tle.language.raw as tle_raw
import triton.language as tl
from triton.experimental.tle.raw import dialect


@lru_cache(None)
def get_num_compute_units(device_index):
    """Validate the gfx938 specialization and return its compute-unit count."""
    properties = torch.cuda.get_device_properties(device_index)
    if getattr(properties, "gcnArchName", "").split(":")[0] != "gfx938":
        raise ValueError("native FP8 MMAC requires gfx938")
    return properties.multi_processor_count


def check_tensor(tensor, *, device, dtype, name, ndim=None):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a Tensor")
    if tensor.device != device or tensor.dtype != dtype or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous {dtype} on {device}")
    if ndim is not None and tensor.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")


@dataclass(frozen=True)
class ExpertWeight:
    data: torch.Tensor
    scales: torch.Tensor
    gate_up: bool
    column_grouped: bool = False

    def __post_init__(self):
        if not isinstance(self.column_grouped, bool):
            raise TypeError("column_grouped must be boolean")
        if not isinstance(self.gate_up, bool):
            raise TypeError("gate_up must be boolean")
        packed_data = self.data
        if (
            not packed_data.is_cuda
            or packed_data.ndim != 6
            or packed_data.dtype != torch.float8_e4m3fn
            or not packed_data.is_contiguous()
        ):
            raise ValueError(
                "native B must be contiguous GPU E4M3FN [E,K/64,N/16,4,16,16]"
            )
        if (
            packed_data.shape[3:] != (4, 16, 16)
            or min(packed_data.shape[:3]) <= 0
            or self.n % 256
        ):
            raise ValueError("native B requires E>0, K>=64 and N%256=0")
        check_tensor(
            self.scales,
            device=packed_data.device,
            dtype=torch.float32,
            name="weight scales",
            ndim=2,
        )
        if self.scales.shape != (self.experts, self.n):
            raise ValueError("bad weight scale shape")
        if packed_data.numel() >= (1 << 32):
            raise ValueError("native B must occupy less than 4 GiB")
        get_num_compute_units(packed_data.device.index)

    @property
    def experts(self):
        return self.data.shape[0]

    @property
    def k(self):
        return self.data.shape[1] * 64

    @property
    def n(self):
        return self.data.shape[2] * 16


def prepare_weight(weight, scales, *, gate_up=False):
    """Pack [E,N,K] once; gate/up input N is [gate...,up...]."""
    if (
        not weight.is_cuda
        or weight.ndim != 3
        or weight.dtype != torch.float8_e4m3fn
        or not weight.is_contiguous()
    ):
        raise ValueError("weight must be contiguous GPU E4M3FN [E,N,K]")
    e, n, k = weight.shape
    if e <= 0 or k <= 0 or k % 64 or n <= 0 or n % 256:
        raise ValueError("requires E>0, K%64=0, N%256=0")
    if weight.numel() >= (1 << 32):
        raise ValueError("native weight must occupy less than 4 GiB")
    check_tensor(
        scales, device=weight.device, dtype=torch.float32, name="weight scales", ndim=2
    )
    if scales.shape != (e, n):
        raise ValueError("weight scales must be [E,N]")
    if gate_up:
        half = n // 2
        weight_bytes = weight.view(torch.uint8)
        interleaved = torch.empty_like(weight_bytes)
        interleaved[:, 0::2, :].copy_(weight_bytes[:, :half, :])
        interleaved[:, 1::2, :].copy_(weight_bytes[:, half:, :])
        weight = interleaved.view(weight.dtype)
        interleaved_scales = torch.empty_like(scales)
        interleaved_scales[:, 0::2].copy_(scales[:, :half])
        interleaved_scales[:, 1::2].copy_(scales[:, half:])
        scales = interleaved_scales
    data = (
        weight.reshape(e, n // 16, 16, k // 64, 4, 16)
        .permute(0, 3, 1, 4, 2, 5)
        .contiguous()
    )
    return ExpertWeight(data, scales, gate_up)


def group_columns(weight):
    """Arrange N64 fragments so each lane owns 16 consecutive logical columns.

    One-time model preparation; K byte layout and logical scale order are kept.
    Idempotent: callers sharing prepared weights need not repack them.
    """
    if not isinstance(weight, ExpertWeight):
        raise TypeError("ExpertWeight required")
    if weight.column_grouped:
        return weight
    e, n, k = weight.experts, weight.n, weight.k
    data = (
        weight.data.reshape(e, k // 64, n // 64, 4, 4, 4, 4, 16)
        .permute(0, 1, 2, 5, 4, 3, 6, 7)
        .contiguous()
        .reshape_as(weight.data)
    )
    return ExpertWeight(data, weight.scales, weight.gate_up, True)


@dataclass(frozen=True)
class MegaMoEWeights:
    """Rank-local packed W13/W2 and their FP32 output-channel scales."""

    w13: ExpertWeight
    w2: ExpertWeight


def prepare_tle_weights(w13, w13_scales, w2, w2_scales) -> MegaMoEWeights:
    """Pack raw FP8 [E,2I,H] W13 and [E,H,I] W2 without changing values.

    W13 input columns are [gate...,up...]; its packed columns are interleaved.
    W2 uses grouped output columns. Pack once before reusing the weights in forward.
    """
    for name, weight in (("w13", w13), ("w2", w2)):
        if not isinstance(weight, torch.Tensor) or weight.dtype != torch.float8_e4m3fn:
            raise TypeError(f"{name} must contain original E4M3FN weights")
    return MegaMoEWeights(
        prepare_weight(w13, w13_scales, gate_up=True),
        group_columns(prepare_weight(w2, w2_scales)),
    )


_GEMM_SOURCE = Path(__file__).with_name("csrc") / "gemm.hip"


@dialect(
    name="hcu",
    file=_GEMM_SOURCE,
    extern_func_name="megamoe_w2",
    deferred=True,
)
def _native_w2(*args, **kwargs):
    """M256/N128/K64 FP8 tile with masked BF16 output stores."""


@dialect(
    name="hcu",
    file=_GEMM_SOURCE,
    extern_func_name="megamoe_w13",
    deferred=True,
)
def _native_w13(*args, **kwargs):
    """FP8 gate/up tile, BF16 SwiGLU and per-row partial amax."""


@triton.jit
def w2_tile(
    A,
    A_scale,
    B,
    B_scale,
    Output,
    compute_row0,
    expert,
    valid_rows,
    col0,
    N: tl.constexpr,
    K: tl.constexpr,
    WEIGHT_BYTES: tl.constexpr,
    STAGING_COLS: tl.constexpr,
    staging_row0,
    staging_col0,
):
    """Compute one W2 tile and write unweighted BF16 to the CTA's stripe.

    A uses expert-aligned K16 compute rows. Source combine applies routing weights.
    """
    lds_buffer = tle.gpu.alloc((4096,), tl.uint32, nv_mma_shared_layout=False)
    lds_base = tle.gpu.local_ptr(lds_buffer, (0,)).to(tl.uint64).to(tl.uint32)
    tle_raw.call(
        _native_w2,
        [
            A.to(tl.pointer_type(tl.uint8)),
            A_scale,
            B.to(tl.pointer_type(tl.uint8)),
            B_scale,
            Output.to(tl.pointer_type(tl.uint16)),
            compute_row0,
            expert,
            valid_rows,
            col0,
            N,
            K,
            WEIGHT_BYTES,
            STAGING_COLS,
            staging_row0,
            staging_col0,
            lds_base,
        ],
        output_indices=[],
    )


@triton.jit
def w13_tile(
    A,
    A_scale,
    B,
    B_scale,
    Activation,
    ActivationAmaxPartials,
    compute_row0,
    route_row0,
    expert,
    valid_rows,
    col0,
    N: tl.constexpr,
    K: tl.constexpr,
    WEIGHT_BYTES: tl.constexpr,
):
    """Compute one gate/up tile, BF16 SwiGLU and I64-group row maxima.

    Every wave enters the MMAC pipeline and CTA barriers, including waves
    beyond valid_rows. Only completely empty M16 groups skip activation math.
    """
    lds_buffer = tle.gpu.alloc((4096,), tl.uint32, nv_mma_shared_layout=False)
    lds_base = tle.gpu.local_ptr(lds_buffer, (0,)).to(tl.uint64).to(tl.uint32)
    tle_raw.call(
        _native_w13,
        [
            A.to(tl.pointer_type(tl.uint8)),
            A_scale,
            B.to(tl.pointer_type(tl.uint8)),
            B_scale,
            Activation.to(tl.pointer_type(tl.uint16)),
            ActivationAmaxPartials,
            compute_row0,
            route_row0,
            expert,
            valid_rows,
            col0,
            N,
            K,
            WEIGHT_BYTES,
            lds_base,
        ],
        output_indices=[],
    )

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

"""Launch configuration and caller-owned workspace and synchronization state."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

import torch

_NUM_LOCAL_PHASES = 9
_NUM_RANK_PHASES = 2
_MAX_SAFE_EPOCH = (1 << 31) - 2

_BLOCK_M_CHOICES = (16, 32, 64, 128)
_BLOCK_N_CHOICES = (32, 64, 128)
_BLOCK_Q_CHOICES = (16, 32, 64, 128, 256)
_BLOCK_R_CHOICES = (4, 8, 16, 32, 64, 128)
_NUM_WARPS_CHOICES = (8,)


def _require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


@dataclass(frozen=True)
class MegaMoETileConfig:
    """Compile-time tile configuration for the Hygon MegaMoE specialization."""

    block_m: int
    block_n: int
    block_q: int
    block_r: int
    num_warps: int


def default_tile_config(tokens_per_rank: int) -> MegaMoETileConfig:
    """Return a native FP8 preparation configuration (MMAC is always M256/N128/K64).

    All shapes use eight wave64 warps. The row preparation bucket follows the
    previously measured full-native path; no reference-GEMM tile is selected.
    """
    _require_positive_int(tokens_per_rank, "tokens_per_rank")
    if tokens_per_rank > 16384:
        raise ValueError("no measured default tile for tokens_per_rank > 16384")
    return MegaMoETileConfig(
        32 if tokens_per_rank <= 512 else 128,
        64 if tokens_per_rank <= 4 else 128,
        64,
        32 if tokens_per_rank <= 512 else 64,
        8,
    )


@dataclass(frozen=True)
class MegaMoETlePlan:
    """Caller-owned native compute state; compact route indices are unchanged.

    ``a1q/a1q_scale`` are the quantized W13 input and its per-row scales;
    ``a2q/a2q_scale`` in the parent context are the quantized W2 input/scales.
    compute_bases=[E+1], block_offsets=[E+1], block_experts=[ceil(R/256)+E].
    a2q in the parent context uses K16 layout with padded_row_capacity(R,E).
    Metadata is rebuilt in the existing device prefix phase each call. For
    native gate/up, a1q and a1q_scale are caller-allocated K16 input storage,
    materialized by a cooperative stage after compact route publication;
    activation_amax_partials in the parent context then has I/64 columns. Q1 and Q2
    enumerate the existing compute_bases row space instead of M256 padding;
    Q2 preparation groups may span experts. Both stages locate rows using
    those intervals without another map or host count readback.

    ``return_tile_cols`` is the CTA-owned stripe capacity: 512, 1024 or 2048.
    ``return_buffer`` is shaped ``[ncta, 256, return_tile_cols]``. Each CTA sends
    its output stripe before reusing its slab. The kernel may choose a smaller
    stripe to preserve parallelism at low device task counts.
    All storage is caller-owned and allocated once.
    """

    compute_bases: torch.Tensor
    block_offsets: torch.Tensor
    block_experts: torch.Tensor
    a1q: torch.Tensor
    a1q_scale: torch.Tensor
    return_buffer: torch.Tensor
    return_tile_cols: int


def padded_row_capacity(total_routes: int, local_experts: int) -> int:
    """Worst-case capacity including at most 15 padding rows per expert."""
    return ((total_routes + 15 * local_experts + 15) // 16) * 16


@dataclass
class MegaMoEContext:
    """Reusable caller-owned communication and scratch workspace.

    DUSHMEM setup, symmetric allocation, peer mapping, tensor construction,
    initial zeroing, and finalization are application responsibilities. The
    five payload tensors plus ``flags_local`` are views into live symmetric
    allocations. Each ``*_table`` is a contiguous device INT64 array of peer
    addresses. Local scratch and ``output`` must remain alive through the
    asynchronous launch.

    ``architecture`` must identify gfx938 (optional feature suffix accepted).
    ``world_size`` is 2, 4, or 8, with contiguous equal expert shards.
    The cooperative launch checks compiled residency; NCTA is not a CU count.
    Peer pull uses at most one reader CTA per CU; inactive reader CTAs
    still participate in every cooperative phase barrier. Each rank pulls
    a token's payload once if any of its local experts is routed that token.
    This is a single-node peer-pull backend, not an RDMA transport.
    input_published=True skips phase0 payload copies. The caller must first
    publish all capacity rows on the same stream (for example with
    ``quantize_publish``), including -1 routes for idle rows.
    Forward inputs must alias q_local/qscale_local/ids_local/route_weights_local
    exactly; published IDs use INT32. The collective epoch barrier remains.

    Capacity views alias this storage, peer tables and lock. Their owner must
    serialize all capacities with one epoch sequence; they are not independent
    contexts. The owner must discard the entire shared workspace on failure.

    The same context must not be used concurrently or from multiple streams.
    It cannot be captured into or replayed from a HIP/CUDA graph.

    ``sync_status`` is a sticky device-side failure flag. Because the forward
    is asynchronous, callers that need to detect a collective timeout must
    call :meth:`raise_if_sync_failed` after the stream is synchronized and
    before consuming the result. A failed context is poisoned and cannot be
    reused.
    """

    rank: int
    world_size: int
    tokens_per_rank: int
    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    architecture: str
    ncta: int
    sync_max_spins: int
    tile: MegaMoETileConfig

    # Symmetric allocation views owned by the caller.
    q_local: torch.Tensor
    qscale_local: torch.Tensor
    ids_local: torch.Tensor
    route_weights_local: torch.Tensor
    partials_local: torch.Tensor
    flags_local: torch.Tensor

    # Device INT64 peer-pointer tables owned by the caller.
    q_table: torch.Tensor
    qscale_table: torch.Tensor
    ids_table: torch.Tensor
    partials_table: torch.Tensor
    flag_table: torch.Tensor

    # Rank-local scratch owned by the caller.
    expert_counts: torch.Tensor
    expert_offsets: torch.Tensor
    expert_write_offsets: torch.Tensor
    route_queue: torch.Tensor
    gathered_q: torch.Tensor
    gathered_qscale: torch.Tensor
    activation: torch.Tensor
    activation_amax_partials: torch.Tensor
    a2q: torch.Tensor
    a2q_scale: torch.Tensor
    phase_done: torch.Tensor
    phase_released: torch.Tensor
    rank_released: torch.Tensor
    sync_status: torch.Tensor
    output: torch.Tensor
    tle_plan: MegaMoETlePlan = field(kw_only=True)
    input_published: bool = False

    epoch: int = 0
    lock: Any = field(default_factory=threading.Lock, repr=False, compare=False)
    _poisoned: bool = field(default=False, init=False, repr=False, compare=False)

    def raise_if_sync_failed(self) -> None:
        """Synchronize and raise if the persistent collective timed out.

        This explicit diagnostic is intentionally outside the fast launch
        path. It performs a device synchronization and a scalar device-to-host
        read, so applications may call it at their existing synchronization
        boundary rather than paying that cost inside every forward.
        """

        with self.lock:
            if self._poisoned:
                raise RuntimeError(
                    "MegaMoE context is poisoned by an earlier launch failure"
                )
            try:
                torch.cuda.synchronize(self.sync_status.device)
                status = int(self.sync_status.item())
            except Exception:
                self._poisoned = True
                raise
            if status != 0:
                self._poisoned = True
                raise RuntimeError(
                    "MegaMoE reported an internal synchronization timeout; "
                    "discard the output and context"
                )

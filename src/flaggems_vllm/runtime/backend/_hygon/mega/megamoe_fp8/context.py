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
    """Select preparation tiles by token capacity.

    All capacities use eight wave64 warps and M256/N128/K64 GEMM tiles.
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
    """Caller-owned GEMM scratch reused across forwards.

    ``compute_bases`` maps experts to 16-row-aligned offsets shared by Q1 and Q2.
    ``block_offsets`` and ``block_experts`` map 256-row GEMM tasks to experts.
    The kernel rebuilds this metadata on each forward. ``a1q`` holds the K16
    W13 input and ``a1q_scale`` holds its per-row scales. Buffer shapes are
    defined in ``WorkspaceLayout``.

    ``return_buffer`` has one ``[256, return_tile_cols]`` W2 staging slab per
    CTA. ``return_tile_cols`` is the maximum stripe width (512, 1024, or 2048).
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

    Targets single-node EP8 on gfx938 with equal, contiguous expert shards.
    Choose an ``ncta`` that fits a cooperative launch. Set up
    peer-addressable symmetric storage and zero synchronization state before
    the first forward. Each ``*_table`` is a contiguous device INT64 array of
    peer addresses in rank order. Keep the workspace and forward tensors alive
    until GPU work completes.

    With ``input_published=True``, fill all capacity rows on the forward stream
    before calling the operator. Use ``-1`` route IDs for idle rows. Forward
    inputs must alias the four published input views, with INT32 route IDs.

    Reuse the workspace serially on one stream. Graph capture and replay are
    unsupported. Capacity views share storage and a lock, but the owner must
    maintain one increasing ``epoch`` sequence across them.

    To detect a collective timeout, call :meth:`raise_if_sync_failed` before
    consuming the result. It synchronizes the device and checks ``sync_status``.
    Discard the entire shared workspace on a collective failure.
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

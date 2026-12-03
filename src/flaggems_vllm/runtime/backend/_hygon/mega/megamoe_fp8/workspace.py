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

"""Collective setup of symmetric payload views and rank-local compute scratch."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Protocol

import torch

from .context import (
    _BLOCK_M_CHOICES,
    _BLOCK_N_CHOICES,
    _BLOCK_Q_CHOICES,
    _BLOCK_R_CHOICES,
    MegaMoEContext,
    MegaMoETileConfig,
    MegaMoETlePlan,
    _require_positive_int,
    default_tile_config,
)
from .layout import WorkspaceLayout, symmetric_specs


class PeerAllocator(Protocol):
    """Provide peer-addressable symmetric storage and peer bases in rank order."""

    rank: int
    world_size: int

    def allocate(self, nbytes: int) -> int: ...

    def peer_bases(self) -> list[int]: ...


_ALIGNMENT = 256


def _align(value: int, alignment: int = _ALIGNMENT) -> int:
    return (value + alignment - 1) // alignment * alignment


def _tensor_from_pointer(pointer: int, shape: tuple[int, ...], dtype, device):
    elements = math.prod(shape)
    storage = torch._C._construct_storage_from_data_pointer(
        pointer, device, elements * dtype.itemsize
    )
    return torch.empty(0, dtype=dtype, device=device).set_(storage).view(shape)


def _symmetric_workspace(
    runtime: PeerAllocator,
    tokens: int,
    hidden: int,
    topk: int,
    device,
):
    definitions = symmetric_specs(tokens, hidden, topk, runtime.world_size)
    offsets = {}
    cursor = 0
    for local_name, shape, dtype, table_name in definitions:
        cursor = _align(cursor)
        offsets[local_name] = (cursor, shape, dtype, table_name)
        cursor += math.prod(shape) * dtype.itemsize
    base = runtime.allocate(_align(cursor))
    peer_bases = runtime.peer_bases()
    values = {}
    for local_name, (offset, shape, dtype, table_name) in offsets.items():
        values[local_name] = _tensor_from_pointer(base + offset, shape, dtype, device)
        if table_name is not None:
            values[table_name] = torch.tensor(
                [peer_base + offset for peer_base in peer_bases],
                dtype=torch.int64,
                device=device,
            )
    return values


def create_context(
    runtime: PeerAllocator,
    tokens: int,
    hidden: int,
    intermediate: int,
    experts: int,
    topk: int,
    ncta: int,
    spins: int,
    device,
    tile: MegaMoETileConfig | None = None,
    return_tile_cols: int = 1024,
) -> MegaMoEContext:
    """Collectively allocate a reusable context on an initialized runtime.

    Allocate in the same order on every rank. The runtime must supply storage
    with zeroed rank flags. Close it collectively after all GPU work using its
    storage and views has completed.
    """
    for name, value in (
        ("tokens", tokens),
        ("hidden", hidden),
        ("intermediate", intermediate),
        ("experts", experts),
        ("topk", topk),
        ("ncta", ncta),
        ("spins", spins),
    ):
        _require_positive_int(value, name)
    if (
        runtime.world_size not in (2, 4, 8)
        or not 0 <= runtime.rank < runtime.world_size
    ):
        raise ValueError("allocator must provide a valid rank and world_size")
    if experts % runtime.world_size or topk > experts:
        raise ValueError("experts must shard evenly and topk cannot exceed experts")
    if tile is None:
        tile = default_tile_config(tokens)
    if not isinstance(tile, MegaMoETileConfig):
        raise TypeError("tile must be MegaMoETileConfig")
    for name, choices in (
        ("block_m", _BLOCK_M_CHOICES),
        ("block_n", _BLOCK_N_CHOICES),
        ("block_q", _BLOCK_Q_CHOICES),
        ("block_r", _BLOCK_R_CHOICES),
        ("num_warps", (8,)),
    ):
        value = getattr(tile, name)
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value not in choices
        ):
            raise ValueError(f"tile.{name} must be one of {choices}")
    if hidden % tile.block_q or intermediate % tile.block_n:
        raise ValueError("preparation tiles must divide their feature dimensions")
    if hidden % 256 or intermediate % 128:
        raise ValueError("native FP8 requires H%256=0 and I%128=0")
    if (
        isinstance(return_tile_cols, bool)
        or not isinstance(return_tile_cols, int)
        or return_tile_cols not in (512, 1024, 2048)
    ):
        raise ValueError("return_tile_cols must be 512, 1024, or 2048")
    symmetric = _symmetric_workspace(runtime, tokens, hidden, topk, device)
    layout = WorkspaceLayout(
        tokens,
        hidden,
        intermediate,
        experts,
        topk,
        runtime.world_size,
        ncta,
        return_tile_cols=return_tile_cols,
    )
    plan = {
        name: torch.empty(shape, dtype=dtype, device=device)
        for name, shape, dtype in layout.plan_specs()
    }
    zeroed = {
        "expert_counts",
        "expert_offsets",
        "expert_write_offsets",
        "phase_done",
        "phase_released",
        "rank_released",
        "sync_status",
    }
    scratch = {
        name: (torch.zeros if name in zeroed else torch.empty)(
            shape, dtype=dtype, device=device
        )
        for name, shape, dtype in layout.scratch_specs()
    }
    architecture = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
    return MegaMoEContext(
        rank=runtime.rank,
        world_size=runtime.world_size,
        tokens_per_rank=tokens,
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_experts=experts,
        top_k=topk,
        architecture=architecture,
        ncta=ncta,
        sync_max_spins=spins,
        tile=tile,
        **symmetric,
        **scratch,
        tle_plan=MegaMoETlePlan(**plan, return_tile_cols=return_tile_cols),
    )


def capacity_view(base: MegaMoEContext, tokens: int) -> MegaMoEContext:
    """View a smaller capacity at the original symmetric addresses.

    Views share device storage, peer tables, and the lock. The host ``epoch``
    and ``_poisoned`` fields belong to each context. The owner must serialize
    launches on one stream, advance one epoch sequence across all views, and
    discard the entire workspace if any view fails.
    """
    _require_positive_int(tokens, "tokens")
    if tokens > base.tokens_per_rank:
        raise ValueError("token capacity is outside the allocated workspace")
    if base._poisoned:
        raise RuntimeError("cannot view a poisoned workspace")
    if tokens == base.tokens_per_rank:
        return base
    layout = replace(WorkspaceLayout.from_context(base), tokens=tokens)

    def view(tensor, shape):
        if tuple(tensor.shape) == shape:
            return tensor
        return tensor.view(-1)[: math.prod(shape)].view(shape)

    payload = {
        name: view(getattr(base, name), shape)
        for name, shape, _, _ in layout.symmetric_specs()
    }
    scratch = {
        name: view(getattr(base, name), shape)
        for name, shape, _ in layout.scratch_specs()
    }
    plan = {
        name: view(getattr(base.tle_plan, name), shape)
        for name, shape, _ in layout.plan_specs()
    }
    return replace(
        base,
        tokens_per_rank=tokens,
        **payload,
        **scratch,
        tle_plan=replace(base.tle_plan, **plan),
    )

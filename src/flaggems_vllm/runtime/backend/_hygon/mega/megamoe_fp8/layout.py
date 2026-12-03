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

"""Host-only buffer shapes shared by allocation, validation and capacity views.

This describes existing separate allocations; it neither changes the device
memory ABI nor adds a device pointer table. Symmetric offsets are fixed when
allocating the maximum capacity and must never be recomputed for a smaller view.
"""

from dataclasses import dataclass

import torch

from .context import _NUM_LOCAL_PHASES, _NUM_RANK_PHASES, padded_row_capacity


def symmetric_specs(tokens, hidden, topk, world):
    """Ordered slab fields: name, shape, dtype, optional peer-table name."""
    return (
        ("q_local", (tokens, hidden), torch.float8_e4m3fn, "q_table"),
        ("qscale_local", (tokens,), torch.float32, "qscale_table"),
        ("ids_local", (tokens, topk), torch.int32, "ids_table"),
        ("route_weights_local", (tokens, topk), torch.float32, None),
        ("partials_local", (tokens, topk, hidden), torch.bfloat16, "partials_table"),
        ("flags_local", (_NUM_RANK_PHASES, world), torch.int32, "flag_table"),
    )


@dataclass(frozen=True)
class WorkspaceLayout:
    """Geometry after scalar/mode validation, with no tensor ownership.

    All shapes describe the current logical capacity. Physical symmetric
    addresses remain those of the original maximum-capacity allocation.
    """

    tokens: int
    hidden: int
    intermediate: int
    experts: int
    topk: int
    world: int
    ncta: int
    return_tile_cols: int

    @classmethod
    def from_context(cls, context):
        return cls(
            context.tokens_per_rank,
            context.hidden_size,
            context.intermediate_size,
            context.num_experts,
            context.top_k,
            context.world_size,
            context.ncta,
            context.tle_plan.return_tile_cols,
        )

    @property
    def local_experts(self):
        return self.experts // self.world

    @property
    def total_tokens(self):
        return self.tokens * self.world

    @property
    def routes(self):
        return self.total_tokens * self.topk

    @property
    def compute_rows(self):
        return padded_row_capacity(self.routes, self.local_experts)

    def symmetric_specs(self):
        return symmetric_specs(self.tokens, self.hidden, self.topk, self.world)

    def plan_specs(self):
        num_local_experts = self.local_experts
        rows = self.compute_rows
        return (
            ("compute_bases", (num_local_experts + 1,), torch.int32),
            ("block_offsets", (num_local_experts + 1,), torch.int32),
            (
                "block_experts",
                ((self.routes + 255) // 256 + num_local_experts,),
                torch.int32,
            ),
            ("a1q", (rows // 16, self.hidden // 64, 4, 16, 16), torch.float8_e4m3fn),
            ("a1q_scale", (rows,), torch.float32),
            ("return_buffer", (self.ncta, 256, self.return_tile_cols), torch.bfloat16),
        )

    def scratch_specs(self):
        num_local_experts = self.local_experts
        rows = self.compute_rows
        return (
            ("expert_counts", (num_local_experts,), torch.int32),
            ("expert_offsets", (num_local_experts + 1,), torch.int32),
            ("expert_write_offsets", (num_local_experts,), torch.int32),
            ("route_queue", (self.routes,), torch.int32),
            ("gathered_q", (self.total_tokens, self.hidden), torch.float8_e4m3fn),
            ("gathered_qscale", (self.total_tokens,), torch.float32),
            ("activation", (self.routes, self.intermediate), torch.bfloat16),
            (
                "activation_amax_partials",
                (self.routes, self.intermediate // 64),
                torch.float32,
            ),
            (
                "a2q",
                (rows // 16, self.intermediate // 64, 4, 16, 16),
                torch.float8_e4m3fn,
            ),
            ("a2q_scale", (rows,), torch.float32),
            ("phase_done", (_NUM_LOCAL_PHASES, self.ncta), torch.int32),
            ("phase_released", (_NUM_LOCAL_PHASES,), torch.int32),
            ("rank_released", (_NUM_RANK_PHASES,), torch.int32),
            ("sync_status", (1,), torch.int32),
            ("output", (self.tokens, self.hidden), torch.bfloat16),
        )

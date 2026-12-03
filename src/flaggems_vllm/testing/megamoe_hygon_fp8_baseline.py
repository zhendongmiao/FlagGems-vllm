"""Benchmark-only prequantized vLLM HCU AgRs + DeepGEMM baseline."""

from contextlib import contextmanager
from dataclasses import replace

import torch


@contextmanager
def native_ep_group(world_size):
    """Set up native vLLM communication for equal per-rank token counts."""
    from vllm.distributed import parallel_state

    parallel_state.init_distributed_environment(backend="nccl")
    try:
        local_rank = parallel_state.get_world_group().local_rank
        singleton_ranks = [[rank] for rank in range(world_size)]
        parallel_state._TP = parallel_state.init_model_parallel_group(
            singleton_ranks, local_rank, "nccl", group_name="tp"
        )
        parallel_state._DP = parallel_state.init_model_parallel_group(
            singleton_ranks, local_rank, "nccl", group_name="dp"
        )
        parallel_state._EP = parallel_state.init_model_parallel_group(
            [list(range(world_size))], local_rank, "nccl", group_name="ep"
        )
        yield parallel_state.get_ep_group().cpu_group
    finally:
        parallel_state.destroy_model_parallel()
        parallel_state.destroy_distributed_environment()


class HcuNativeEpFp8Baseline:
    """Use vLLM's native collectives and HCU FP8 experts without a model runner."""

    def __init__(self, shape, weight_tensors, device):
        from deepgemm import marlin_fp8_contiguous_weight
        from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager
        from vllm.distributed.parallel_state import get_ep_group
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.config import (
            FusedMoEConfig,
            FusedMoEParallelConfig,
            RoutingMethodType,
            fp8_w8a8_moe_quant_config,
        )
        from vllm_hcu.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
            DeepGemmExperts,
        )

        tokens, hidden, intermediate, experts, top_k = shape
        group = get_ep_group()
        local_experts = experts // group.world_size
        global_tokens = tokens * group.world_size
        self.activation = MoEActivation.SILU
        self.manager = AgRsAll2AllManager(group.cpu_group)
        self.global_experts = experts
        start = group.rank_in_group * local_experts
        self.expert_map = torch.full((experts,), -1, dtype=torch.int32, device=device)
        self.expert_map[start : start + local_experts] = torch.arange(
            local_experts, dtype=torch.int32, device=device
        )
        parallel = replace(
            FusedMoEParallelConfig.make_no_parallel(),
            use_ep=True,
            ep_size=group.world_size,
            ep_rank=group.rank_in_group,
        )
        config = FusedMoEConfig(
            num_experts=experts,
            experts_per_token=top_k,
            hidden_dim=hidden,
            intermediate_size=intermediate,
            num_local_experts=local_experts,
            num_logical_experts=experts,
            activation=self.activation,
            device=device,
            routing_method=RoutingMethodType.Unspecified,
            moe_parallel_config=parallel,
            in_dtype=torch.bfloat16,
            max_num_tokens=global_tokens,
        )
        w13, s13, w2, s2 = weight_tensors
        quant = fp8_w8a8_moe_quant_config(
            w1_scale=s13,
            w2_scale=s2,
            per_act_token_quant=True,
            per_out_ch_quant=True,
        )
        self.experts = DeepGemmExperts(config, quant)
        self.w13 = marlin_fp8_contiguous_weight(w13)
        self.w2 = marlin_fp8_contiguous_weight(w2)
        scratch_shapes = self.experts.workspace_shapes(
            global_tokens,
            2 * intermediate,
            hidden,
            top_k,
            experts,
            local_experts,
            None,
            self.activation,
        )
        self.workspace13, self.workspace2, self.partial = (
            torch.empty(dimensions, device=device, dtype=torch.bfloat16)
            for dimensions in scratch_shapes
        )

    def __call__(self, input_fp8, input_scales, topk_ids, topk_weights):
        gathered, weights, ids, extras = self.manager.dispatch(
            input_fp8,
            topk_weights,
            topk_ids,
            is_sequence_parallel=True,
            extra_tensors=[input_scales],
        )
        self.experts.apply(
            output=self.partial,
            hidden_states=gathered,
            w1=self.w13,
            w2=self.w2,
            topk_weights=weights,
            topk_ids=ids,
            activation=self.activation,
            global_num_experts=self.global_experts,
            expert_map=self.expert_map,
            a1q_scale=extras[0],
            a2_scale=None,
            workspace13=self.workspace13,
            workspace2=self.workspace2,
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )
        return self.manager.combine(self.partial, is_sequence_parallel=True)

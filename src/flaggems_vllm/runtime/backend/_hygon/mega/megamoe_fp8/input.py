"""BF16 input producer for caller-owned symmetric MegaMoE payloads."""

import torch
import triton
import triton.language as tl


@triton.jit
def _quantize_publish(
    HiddenStates,
    TopkIds,
    TopkWeights,
    OutputFP8,
    OutputScale,
    OutputIds,
    OutputWeights,
    num_tokens,
    HIDDEN: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    TOPK_POW2: tl.constexpr,
):
    token = tl.program_id(0)
    cols = tl.arange(0, BLOCK_H)
    token_live = token < num_tokens
    values = tl.load(
        HiddenStates + token * HIDDEN + cols, token_live & (cols < HIDDEN), other=0
    ).to(tl.float32)
    amax = tl.max(tl.abs(values))
    scale = tl.maximum(amax / 448.0, 1.0 / (448.0 * 512.0))
    normalized = tl.div_rn(values, scale)
    quantized = tl.clamp(normalized, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(OutputFP8 + token * HIDDEN + cols, quantized, cols < HIDDEN)
    tl.store(OutputScale + token, tl.where(token_live, scale, 0.0))
    slot = tl.arange(0, TOPK_POW2)
    expert_ids = tl.load(
        TopkIds + token * TOPK + slot, token_live & (slot < TOPK), other=-1
    )
    route_weights = tl.load(
        TopkWeights + token * TOPK + slot, token_live & (slot < TOPK), other=0.0
    )
    tl.store(OutputIds + token * TOPK + slot, expert_ids.to(tl.int32), slot < TOPK)
    tl.store(OutputWeights + token * TOPK + slot, route_weights, slot < TOPK)


def quantize_publish(hidden_states, topk_ids, topk_weights, context):
    """Quantize BF16 input into the context's symmetric input views.

    Uses vLLM-style per-token E4M3FN quantization. Tail rows have zero bytes,
    scales, and weights, with ``-1`` IDs, including on idle ranks. To skip input
    copies, set ``context.input_published`` and pass the published views to
    forward on the same stream. View ``qscale_local`` as ``[T, 1]`` for forward.
    """
    if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 2:
        raise ValueError("producer input must be a rank-2 tensor")
    num_tokens, hidden_size = hidden_states.shape
    token_capacity, top_k = context.tokens_per_rank, context.top_k
    quant_dtype = context.q_local.dtype
    if quant_dtype != torch.float8_e4m3fn:
        raise TypeError("producer context requires E4M3FN")
    for tensor, shape, dtype in (
        (context.q_local, (token_capacity, hidden_size), quant_dtype),
        (context.qscale_local, (token_capacity,), torch.float32),
        (context.ids_local, (token_capacity, top_k), torch.int32),
        (context.route_weights_local, (token_capacity, top_k), torch.float32),
    ):
        if tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError(
                "producer destinations must match the context payload contract"
            )
    if token_capacity <= 0 or hidden_size <= 0 or top_k <= 0:
        raise ValueError("producer capacity and dimensions must be positive")
    if (
        hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or hidden_size != context.hidden_size
        or num_tokens > token_capacity
    ):
        raise ValueError(
            "producer requires contiguous BF16 [live_rows,H] within capacity"
        )
    if (
        topk_ids.shape != (num_tokens, top_k)
        or topk_ids.dtype not in (torch.int32, torch.int64)
        or not topk_ids.is_contiguous()
    ):
        raise ValueError("producer IDs must be contiguous INT32/INT64 [live_rows,topk]")
    if (
        topk_weights.shape != (num_tokens, top_k)
        or topk_weights.dtype != torch.float32
        or not topk_weights.is_contiguous()
    ):
        raise ValueError("producer weights must be contiguous FP32 [live_rows,topk]")
    if any(
        tensor.device != hidden_states.device
        for tensor in (
            topk_ids,
            topk_weights,
            context.q_local,
            context.qscale_local,
            context.ids_local,
            context.route_weights_local,
        )
    ):
        raise ValueError("producer inputs and context must share a device")
    with torch.cuda.device(hidden_states.device):
        _quantize_publish[(token_capacity,)](
            hidden_states,
            topk_ids,
            topk_weights,
            context.q_local,
            context.qscale_local,
            context.ids_local,
            context.route_weights_local,
            num_tokens,
            HIDDEN=hidden_size,
            TOPK=top_k,
            BLOCK_H=triton.next_power_of_2(hidden_size),
            TOPK_POW2=triton.next_power_of_2(top_k),
            num_warps=8,
        )

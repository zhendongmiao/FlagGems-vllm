"""Hygon FP8 MegaMoE entry point with optional FlagTree raw TLE support."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..mega.megamoe_fp8 import MegaMoEContext, MegaMoEWeights

logger = logging.getLogger(__name__)


def megamoe_fp8(
    input_fp8: torch.Tensor,
    input_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    weights: MegaMoEWeights,
    context: MegaMoEContext,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run a distributed gfx938 FP8 forward with caller-owned weights and context."""
    logger.debug("GEMS_HYGON MEGAMOE_FP8")
    try:
        from ..mega.megamoe_fp8 import megamoe_fp8 as launch
    except ModuleNotFoundError as error:
        if not (error.name or "").startswith("triton.experimental.tle"):
            raise
        raise NotImplementedError("megamoe_fp8 requires FlagTree raw TLE") from error

    return launch(
        input_fp8, input_scales, topk_ids, topk_weights, weights, context, output
    )

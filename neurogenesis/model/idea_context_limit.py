"""Widen and amplify prefix-conditioned logit readout without inflating static bias."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .idea_prefix_logits import LOGIT_LIMIT, PrefixLogitAdapter


CONTEXT_LIMIT = 2.0
CONTEXT_GAIN = 1.5


class ContextLimitAdapter(PrefixLogitAdapter):
    """Keep static vocabulary bias calibrated to LOGIT_LIMIT while boosting prefix evidence.

    Separating the context-conditioned readout gain (`context_gain`) and output cap
    (`context_limit`) from the context-free bias allows fast adaptation within short
    update budgets without pushing global unigram bias into cross-document forgetting.
    """

    def __init__(
        self,
        d_model: int,
        hidden: int,
        vocab_size: int,
        *,
        context_limit: float = CONTEXT_LIMIT,
        context_gain: float = CONTEXT_GAIN,
    ) -> None:
        if (
            type(context_limit) not in (int, float)
            or not math.isfinite(context_limit)
            or context_limit <= LOGIT_LIMIT
        ):
            raise ValueError("context_limit must be finite and exceed LOGIT_LIMIT")
        if (
            type(context_gain) not in (int, float)
            or not math.isfinite(context_gain)
            or context_gain <= 0
        ):
            raise ValueError("context_gain must be a finite positive number")
        super().__init__(d_model, hidden, vocab_size)
        self.context_limit = float(context_limit)
        self.context_gain = float(context_gain)

    def _calibrated_bias(self) -> torch.Tensor:
        # Solve L * tanh(b' / L) = B * tanh(b / B) so zero-context output matches PrefixLogitAdapter.
        bias = self.logit_readout.bias
        work = bias.float() if bias.dtype in (torch.float16, torch.bfloat16) else bias
        ratio = (LOGIT_LIMIT / self.context_limit) * (work / LOGIT_LIMIT).tanh()
        edge = 1.0 - torch.finfo(work.dtype).eps
        return (self.context_limit * ratio.clamp(-edge, edge).atanh()).to(bias.dtype)

    def logit_delta(self, h: torch.Tensor) -> torch.Tensor:
        features = self.context_proj(F.layer_norm(h, (h.size(-1),)))
        accumulation_dtype = (
            torch.float32 if features.dtype in (torch.float16, torch.bfloat16) else features.dtype
        )
        prefix_sum = features.cumsum(dim=-2, dtype=accumulation_dtype)
        count = torch.arange(1, h.size(-2) + 1, device=h.device, dtype=prefix_sum.dtype)
        context = (prefix_sum / count.unsqueeze(-1)).tanh().to(features.dtype)
        context_term = self.context_gain * F.linear(context, self.logit_readout.weight)
        delta = context_term + self._calibrated_bias()
        return self.context_limit * (delta / self.context_limit).tanh()

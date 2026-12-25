"""A bounded logit readout of the causal prefix for residual adapters."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .structural import ResidualAdapter


LOGIT_LIMIT = 0.5
CONTEXT_RANK = 2


class PrefixLogitAdapter(ResidualAdapter):
    """Keep the hidden residual and learn a separate readout at the output.

    The prefix mean is computed within each sequence. Only the projection
    and vocabulary readout persist across sequences and checkpoints.
    """

    def __init__(self, d_model: int, hidden: int, vocab_size: int) -> None:
        super().__init__(d_model, hidden)
        self.context_proj = nn.Linear(d_model, CONTEXT_RANK, bias=False)
        self.logit_readout = nn.Linear(CONTEXT_RANK, vocab_size)
        nn.init.zeros_(self.logit_readout.weight)
        nn.init.zeros_(self.logit_readout.bias)

    def _prefix_context(self, h: torch.Tensor) -> torch.Tensor:
        features = self.context_proj(F.layer_norm(h, (h.size(-1),)))
        accumulation_dtype = (
            torch.float32 if features.dtype in (torch.float16, torch.bfloat16) else features.dtype
        )
        prefix_sum = features.cumsum(dim=-2, dtype=accumulation_dtype)
        count = torch.arange(1, h.size(-2) + 1, device=h.device, dtype=prefix_sum.dtype)
        return (prefix_sum / count.unsqueeze(-1)).tanh().to(features.dtype)

    def logit_delta(self, h: torch.Tensor) -> torch.Tensor:
        delta = self.logit_readout(self._prefix_context(h))
        return LOGIT_LIMIT * (delta / LOGIT_LIMIT).tanh()

"""Read both endpoints of a transition using one causal address distribution."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .idea_successor import READ_SCALE, SuccessorRead


SOURCE_SCALE = 2.0


class TransitionRead(SuccessorRead):
    """Give each expert independent channel gains for the source and successor."""

    def __init__(self, dim: int) -> None:
        super().__init__(dim)
        self.source_gain = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.size(1)
        if length < 2:
            return torch.zeros_like(x)

        # Keep SuccessorRead's self match as a null option for both endpoints.
        address = F.normalize(x.float(), dim=-1, eps=1e-6)
        scores = (address @ address.transpose(1, 2)) * math.sqrt(x.size(-1))
        future = torch.ones(length, length, device=x.device, dtype=torch.bool).triu(1)
        weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
        # Only completed transitions j -> j+1 with j < t may supply a value.
        past = weights[:, :, :-1].tril(-1).to(x.dtype)
        successor = past @ x[:, 1:]
        source = past @ x[:, :-1]
        return (
            successor * (READ_SCALE * self.gain).to(successor.dtype)
            + source * (SOURCE_SCALE * self.source_gain).to(source.dtype)
        )

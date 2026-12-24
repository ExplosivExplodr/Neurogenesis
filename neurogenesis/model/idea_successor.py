"""Causal content-addressed reads of transitions within a sequence."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


READ_SCALE = 8.0


class SuccessorRead(nn.Module):
    """Read successors of similar past states, with a learned gain per channel.

    The self match competes in the softmax but contributes no value. This
    lets a novel query put most of its probability on an empty read.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is the expert's pre-attention RMSNorm output.
        length = x.size(1)
        if length < 2:
            return torch.zeros_like(x)
        address = F.normalize(x.float(), dim=-1, eps=1e-6)
        scores = (address @ address.transpose(1, 2)) * math.sqrt(x.size(-1))
        future = torch.ones(length, length, device=x.device, dtype=torch.bool).triu(1)
        weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
        # Column j points to value j+1, so only j < t may contribute at t.
        past = weights[:, :, :-1].tril(-1).to(x.dtype)
        read = past @ x[:, 1:]
        return read * (READ_SCALE * self.gain).to(read.dtype)

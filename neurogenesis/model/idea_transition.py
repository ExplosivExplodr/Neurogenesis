"""Read both endpoints of a transition using one causal address distribution."""

from __future__ import annotations

import torch
import torch.nn as nn

from .idea_successor import READ_SCALE, SuccessorRead


SOURCE_SCALE = 2.0


class TransitionRead(SuccessorRead):
    """Give each expert independent channel gains for the source and successor."""

    def __init__(self, dim: int) -> None:
        super().__init__(dim)
        self.source_gain = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) < 2:
            return torch.zeros_like(x)

        # Keep SuccessorRead's self match as a null option for both endpoints.
        # Combine channel-scaled endpoints before the matmul to halve O(B*L^2*D) GEMMs.
        past = self._causal_past_weights(x)
        values = (
            x[:, 1:] * (READ_SCALE * self.gain).to(x.dtype)
            + x[:, :-1] * (SOURCE_SCALE * self.source_gain).to(x.dtype)
        )
        return past @ values

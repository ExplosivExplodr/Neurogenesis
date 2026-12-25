"""Phase-free monotone linear-slope causal self-attention for MoE experts (+n_heads params).

Replaces periodic RoPE inside newly created transformer experts with learned per-head
linear distance slopes initialized to (1.0, 0.0, 0.0, -1.0): primacy, pure content,
pure content, and recency. Eliminates periodic RoPE phase aliasing across unseen
sequence lengths while adding only `n_heads` scalar parameters per expert.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from .transformer import CausalSelfAttention


MONO_SLOPES = (1.0, 0.0, 0.0, -1.0)


class MonotoneSelfAttention(CausalSelfAttention):
    """Causal self-attention with learned per-head monotone distance slopes (no RoPE)."""

    def __init__(self, cfg: ModelConfig, slopes: tuple[float, ...] = MONO_SLOPES) -> None:
        super().__init__(cfg)
        if not slopes:
            raise ValueError("slopes must be nonempty")
        pattern = [float(slopes[i % len(slopes)]) for i in range(self.n_heads)]
        self.slope = nn.Parameter(torch.tensor(pattern, dtype=torch.float32))
        max_t = max(1, int(cfg.max_seq_len))
        pos = torch.arange(max_t)
        dist = (pos[:, None] - pos[None, :]).to(torch.float32)
        future = torch.ones(max_t, max_t, dtype=torch.bool).triu(1)
        self.register_buffer("_dist", dist, persistent=False)
        self.register_buffer("_future", future, persistent=False)

    def _causal_distance(self, t: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if t <= self._dist.size(0):
            return self._dist[:t, :t].to(device=device, dtype=dtype), self._future[:t, :t].to(device=device)
        pos = torch.arange(t, device=device)
        dist = (pos[:, None] - pos[None, :]).to(dtype)
        future = torch.ones(t, t, dtype=torch.bool, device=device).triu(1)
        return dist, future

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        dist, future = self._causal_distance(t, x.device, q.dtype)
        bias = (self.slope.to(q.dtype).view(1, -1, 1, 1) * dist.view(1, 1, t, t)).masked_fill(
            future.view(1, 1, t, t), float("-inf")
        )
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(b, t, d)
        return self.proj(y)

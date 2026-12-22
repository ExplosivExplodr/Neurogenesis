"""Fast-weight memory layers (Phase 3).

A fast-weight layer keeps a *runtime-written* matrix state that is updated by
outer products during the forward pass (no gradient descent, no slow-weight
change) and reads it with a learned query. In sequence form the parallel
computation is equivalent to the recurrence

    F_t = decay * F_{t-1} + v_t phi(k_t)^T        (fast-weight matrix)
    z_t = decay * z_{t-1} + phi(k_t)              (normaliser state)
    r_t = (F_t phi(q_t)) / (z_t . phi(q_t))
    h'_t = h_t + gate * W_o(RMSNorm(r_t))

with phi(x) = elu(x) + 1 (a positive kernel so reads are convex combinations of
written values). `decay` in (0, 1) is learnable, `gate` is per-channel and
initialised to zero, so inserting a layer is exactly identity-preserving.

The slow parameters are the projections (w_k, w_q, w_v, w_o), the read norm,
the decay and the gate. The state (F, z) is fast: it exists only for the
sequence being processed. This is the Phase 3 fast-weight mechanism; slow-weight
consolidation lives in `neurogenesis.consolidation`.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import FastWeightsConfig, ModelConfig
from .transformer import RMSNorm, TransformerLM


def _features(x: torch.Tensor) -> torch.Tensor:
    return F.elu(x) + 1.0


class FastWeightMemory(nn.Module):
    """Gated residual fast-weight memory over a hidden-state sequence."""

    def __init__(
        self,
        d_model: int,
        d_k: int = 32,
        decay_init: float = 0.95,
        gate_init: float = 0.0,
        init_std: float = 0.2,
    ) -> None:
        super().__init__()
        if d_k <= 0:
            raise ValueError("d_k must be positive")
        if not (0.0 < decay_init < 1.0):
            raise ValueError("decay_init must be in (0, 1)")
        if init_std <= 0:
            raise ValueError("init_std must be positive")
        self.d_model = int(d_model)
        self.d_k = int(d_k)
        self.init_std = float(init_std)
        self.w_k = nn.Linear(d_model, d_k, bias=False)
        self.w_q = nn.Linear(d_model, d_k, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.read_norm = RMSNorm(d_model)
        # Scalar decay logit; sigmoid maps to (0, 1).
        self.decay_logit = nn.Parameter(
            torch.tensor(math.log(decay_init / (1.0 - decay_init)), dtype=torch.float32)
        )
        self.gate = nn.Parameter(torch.full((d_model,), float(gate_init)))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.w_k.weight, mean=0.0, std=self.init_std)
        nn.init.normal_(self.w_q.weight, mean=0.0, std=self.init_std)
        nn.init.normal_(self.w_v.weight, mean=0.0, std=self.init_std)
        # Output projects a normalised read back to the residual stream at O(1) scale,
        # so the zero gate has a meaningful gradient from the first step.
        nn.init.normal_(self.w_o.weight, mean=0.0, std=1.0 / math.sqrt(self.d_model))
        nn.init.ones_(self.read_norm.weight)

    @property
    def decay(self) -> torch.Tensor:
        return torch.sigmoid(self.decay_logit)

    def _kernel_and_values(self, h: torch.Tensor):
        k = _features(self.w_k(h))
        q = _features(self.w_q(h))
        v = self.w_v(h)
        return k, q, v

    def _read_to_hidden(self, read: torch.Tensor) -> torch.Tensor:
        return self.gate * self.w_o(self.read_norm(read))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Parallel causal form. h: (B, T, D) -> h + gated memory read, same shape."""
        if h.dim() != 3:
            raise ValueError(f"FastWeightMemory expects (B, T, D) input, got {tuple(h.shape)}")
        _, T, _ = h.shape
        k, q, v = self._kernel_and_values(h)
        lam = self.decay.to(h.dtype)
        idx = torch.arange(T, device=h.device)
        causal = idx[:, None] >= idx[None, :]
        distance = (idx[:, None] - idx[None, :]).clamp(min=0).to(h.dtype)
        decay = lam.pow(distance) * causal
        scores = torch.einsum("btd,bsd->bts", q, k) * (self.d_k ** -0.5) * decay
        num = torch.einsum("bts,bsd->btd", scores, v)
        den = scores.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        read = num / den
        return h + self._read_to_hidden(read)

    def forward_recurrent(self, h: torch.Tensor) -> torch.Tensor:
        """Explicit fast-weight recurrence (reference form used by tests)."""
        if h.dim() != 3:
            raise ValueError(f"FastWeightMemory expects (B, T, D) input, got {tuple(h.shape)}")
        B, T, _ = h.shape
        k, q, v = self._kernel_and_values(h)
        lam = self.decay.to(h.dtype)
        F_state = h.new_zeros(B, self.d_model, self.d_k)  # fast-weight matrix
        z_state = h.new_zeros(B, self.d_k)  # normaliser state
        reads = []
        for t in range(T):
            F_state = lam * F_state + v[:, t].unsqueeze(-1) * k[:, t].unsqueeze(1)
            z_state = lam * z_state + k[:, t]
            raw = F_state @ q[:, t].unsqueeze(-1)  # (B, D, 1)
            raw = raw.squeeze(-1) * (self.d_k ** -0.5)
            norm = (z_state * q[:, t]).sum(dim=-1, keepdim=True) * (self.d_k ** -0.5)
            reads.append(raw / norm.clamp(min=1e-6))
        read = torch.stack(reads, dim=1)
        return h + self._read_to_hidden(read)

    def gate_values(self) -> dict:
        return {
            "gate_abs_mean": float(self.gate.detach().abs().mean().cpu()),
            "gate_abs_max": float(self.gate.detach().abs().max().cpu()),
            "decay": float(self.decay.detach().cpu()),
        }


class FastWeightLM(nn.Module):
    """Cortex (baseline transformer) plus fast-weight layers at chosen depths.

    Depth -1 applies a layer to the token embeddings before block 0; depth k
    (0-based) applies it after block k.
    """

    def __init__(self, model_cfg: ModelConfig, fw_cfg: FastWeightsConfig) -> None:
        super().__init__()
        if not fw_cfg.enabled:
            raise ValueError("FastWeightLM requires fast_weights.enabled=true")
        for depth in fw_cfg.depths:
            if not (-1 <= depth < model_cfg.n_layers):
                raise ValueError(
                    f"fast_weights depth {depth} out of range for n_layers={model_cfg.n_layers}"
                )
        if len(set(fw_cfg.depths)) != len(fw_cfg.depths):
            raise ValueError("fast_weights.depths contains duplicates")
        self.model_config = model_cfg
        self.fast_weights_config = fw_cfg
        self.depths = list(fw_cfg.depths)
        self._depth_to_slot = {depth: slot for slot, depth in enumerate(self.depths)}
        self.cortex = TransformerLM(model_cfg)
        self.fast = nn.ModuleList(
            [
                FastWeightMemory(
                    model_cfg.d_model,
                    d_k=fw_cfg.d_k,
                    decay_init=fw_cfg.decay_init,
                    gate_init=fw_cfg.gate_init,
                    init_std=fw_cfg.init_std,
                )
                for _ in self.depths
            ]
        )

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        cortex = self.cortex
        if idx.size(1) > self.model_config.max_seq_len:
            raise ValueError(
                f"sequence length {idx.size(1)} exceeds max_seq_len {self.model_config.max_seq_len}"
            )
        x = cortex.tok_emb(idx)
        slot = self._depth_to_slot.get(-1)
        if slot is not None:
            x = self.fast[slot](x)
        for depth, block in enumerate(cortex.blocks):
            x = block(x, cortex.rope_cos, cortex.rope_sin)
            slot = self._depth_to_slot.get(depth)
            if slot is not None:
                x = self.fast[slot](x)
        x = cortex.norm(x)
        logits = cortex.lm_head(x)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    # -- parameter groups --------------------------------------------------
    def cortex_parameters(self):
        return self.cortex.parameters()

    def fast_parameters(self):
        return self.fast.parameters()

    def freeze_cortex(self) -> None:
        for p in self.cortex.parameters():
            p.requires_grad_(False)

    def load_cortex_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load baseline weights into the cortex; rejects any key/shape mismatch."""
        expected = self.cortex.state_dict()
        missing = set(expected) - set(state_dict)
        unexpected = set(state_dict) - set(expected)
        if missing or unexpected:
            raise ValueError(
                f"cortex state_dict key mismatch (missing={sorted(missing)}, "
                f"unexpected={sorted(unexpected)})"
            )
        for key, value in expected.items():
            if tuple(state_dict[key].shape) != tuple(value.shape):
                raise ValueError(
                    f"cortex state_dict shape mismatch for {key}: "
                    f"{tuple(state_dict[key].shape)} vs {tuple(value.shape)}"
                )
        self.cortex.load_state_dict(state_dict, strict=True)

    def gate_values(self) -> list[dict]:
        return [
            {"depth": depth, **layer.gate_values()}
            for depth, layer in zip(self.depths, self.fast)
        ]

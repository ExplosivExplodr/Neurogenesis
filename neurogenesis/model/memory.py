"""Identity-preserving memory layers and the combined plastic model.

A memory layer is a residual side path inserted after a cortex block:

    h' = h + g * M(h)

- M is a trainable slot-memory module (query -> attend over learned slots -> read).
- g is a per-channel gate initialised to zero, so at insertion h' == h exactly.
- In "memory" training mode the cortex is frozen, so the gate is the only route
  by which memory can influence behaviour; cortex weights are left untouched.

This is the Phase 1 mechanism only. It is not the fast-weight / consolidation
machinery planned for Phase 3.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..config import MemoryConfig, ModelConfig
from .transformer import TransformerLM


class MemoryModule(nn.Module):
    """Trainable slot memory: queries attend over learned key/value slots."""

    def __init__(self, model_cfg: ModelConfig, memory_cfg: MemoryConfig) -> None:
        super().__init__()
        d_model = model_cfg.d_model
        self.n_slots = memory_cfg.n_slots
        self.d_mem = memory_cfg.d_mem
        self.scale = 1.0 / math.sqrt(memory_cfg.d_mem)
        self.w_q = nn.Linear(d_model, memory_cfg.d_mem, bias=False)
        self.slot_keys = nn.Parameter(torch.empty(memory_cfg.n_slots, memory_cfg.d_mem))
        self.slot_values = nn.Parameter(torch.empty(memory_cfg.n_slots, d_model))
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.w_q.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.slot_keys, mean=0.0, std=0.02)
        nn.init.normal_(self.slot_values, mean=0.0, std=0.02)
        nn.init.normal_(self.w_o.weight, mean=0.0, std=0.02)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, T, D)
        query = self.w_q(h)  # (B, T, d_mem)
        scores = torch.matmul(query, self.slot_keys.t()) * self.scale  # (B, T, n_slots)
        weights = torch.softmax(scores.float(), dim=-1).to(h.dtype)
        read = torch.matmul(weights, self.slot_values)  # (B, T, D)
        return self.w_o(read)


class MemoryLayer(nn.Module):
    """Gated residual wrapper around a `MemoryModule`; identity at initialisation."""

    def __init__(self, model_cfg: ModelConfig, memory_cfg: MemoryConfig) -> None:
        super().__init__()
        self.memory = MemoryModule(model_cfg, memory_cfg)
        self.gate = nn.Parameter(torch.full((model_cfg.d_model,), float(memory_cfg.gate_init)))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.gate * self.memory(h)


class PlasticLM(nn.Module):
    """Cortex (baseline transformer) plus memory layers inserted at chosen depths."""

    def __init__(self, model_cfg: ModelConfig, memory_cfg: MemoryConfig) -> None:
        super().__init__()
        if not memory_cfg.enabled:
            raise ValueError("PlasticLM requires memory.enabled=true")
        for depth in memory_cfg.depths:
            if not (0 <= depth < model_cfg.n_layers):
                raise ValueError(
                    f"memory depth {depth} out of range for n_layers={model_cfg.n_layers}"
                )
        if len(set(memory_cfg.depths)) != len(memory_cfg.depths):
            raise ValueError("memory.depths contains duplicates")
        self.model_config = model_cfg
        self.memory_config = memory_cfg
        self.depths = list(memory_cfg.depths)
        self._depth_to_slot = {depth: slot for slot, depth in enumerate(self.depths)}
        self.cortex = TransformerLM(model_cfg)
        self.memory = nn.ModuleList(
            [MemoryLayer(model_cfg, memory_cfg) for _ in self.depths]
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
        for depth, block in enumerate(cortex.blocks):
            x = block(x, cortex.rope_cos, cortex.rope_sin)
            slot = self._depth_to_slot.get(depth)
            if slot is not None:
                x = self.memory[slot](x)
        x = cortex.norm(x)
        logits = cortex.lm_head(x)
        if targets is None:
            return logits
        import torch.nn.functional as F

        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    # -- parameter groups -------------------------------------------------
    def cortex_parameters(self):
        return self.cortex.parameters()

    def memory_parameters(self):
        return self.memory.parameters()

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
            {
                "depth": depth,
                "gate_abs_mean": float(layer.gate.detach().abs().mean().cpu()),
                "gate_abs_max": float(layer.gate.detach().abs().max().cpu()),
            }
            for depth, layer in zip(self.depths, self.memory)
        ]

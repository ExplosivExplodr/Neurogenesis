"""The hippocampal network (Phase 2).

The hippocampus is a *separate* neural network that cooperates with the cortex
without sharing or modifying its weights:

    cortex taps (hidden states after chosen blocks)
        -> per-depth projections + learned layer-relationship weighting -> fused code
        -> key / query / value encoders
        -> associative memory (learned semantic slots)
        -> episodic memory (runtime-written experience slots)
        -> readout + zero-initialised gate -> residual feedback to the cortex

Two interaction patterns are provided by `HippocampalLM`:

1. Language-model / per-token path (`forward`):
   every token position gets a read from the learned associative memory,
   fed back as a residual on the final hidden state:
       h' = h + g * W_out(read(q(h)))

2. Episodic retrieval path (`encode_experiences`, `write_experiences`,
   `query_with_feedback`):
   each experience [key, value] is encoded from cortex taps into a key/value
   code and appended to the episodic store. A query [<query>, key] retrieves
   the associated value code and feeds it back at the last token position.

As in Phase 1, `g = 0` at insertion, so the cortex output is exactly unchanged
until the hippocampus learns to communicate. The hippocampus itself has its own
parameters (`hippocampus.*` namespace) and is trained by gradient descent.

This is not yet the fast/slow-weight consolidation of Phase 3: episodic entries
are written into a hippocampal buffer and retrieved by soft attention; no
cortical weight is modified by experience in Phase 2.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import HippocampusConfig, ModelConfig
from .transformer import TransformerLM


def _mlp(d_in: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_out), nn.GELU(), nn.Linear(d_out, d_out))


class Hippocampus(nn.Module):
    """Associative + episodic memory network with learned layer relationships."""

    def __init__(self, model_cfg: ModelConfig, hippo_cfg: HippocampusConfig) -> None:
        super().__init__()
        if not hippo_cfg.enabled:
            raise ValueError("Hippocampus requires hippocampus.enabled=true")
        self.config = hippo_cfg
        self.tap_depths = list(hippo_cfg.tap_depths)
        self.d_h = int(hippo_cfg.d_h)
        self.n_slots = int(hippo_cfg.n_slots)
        self.use_episodic = bool(hippo_cfg.use_episodic)
        self.use_associative = bool(hippo_cfg.use_associative)
        d_model = model_cfg.d_model

        # cortex -> hippocampus: one projection per tapped depth
        self.tap_proj = nn.ModuleList(
            [nn.Linear(d_model, self.d_h, bias=False) for _ in self.tap_depths]
        )
        # relationship learning: which tapped layer should this code rely on?
        # Zero-initialised last layer => uniform weights over depths at insertion.
        self.tap_score = nn.ModuleList(
            [nn.Linear(self.d_h, 1, bias=False) for _ in self.tap_depths]
        )
        for score in self.tap_score:
            nn.init.zeros_(score.weight)

        self.key_net = _mlp(self.d_h, self.d_h)
        self.query_net = _mlp(self.d_h, self.d_h)
        self.value_net = _mlp(self.d_h, self.d_h)

        # learned associative representations ("semantic" slots)
        if self.use_associative:
            if hippo_cfg.n_assoc <= 0:
                raise ValueError("hippocampus.use_associative requires hippocampus.n_assoc > 0")
            self.n_assoc = int(hippo_cfg.n_assoc)
            self.assoc_keys = nn.Parameter(torch.randn(self.n_assoc, self.d_h) * 0.02)
            self.assoc_values = nn.Parameter(torch.randn(self.n_assoc, self.d_h) * 0.02)
            self.assoc_proj = nn.Linear(self.d_h, self.d_h, bias=False)
        else:
            self.n_assoc = 0
            self.assoc_keys = None
            self.assoc_values = None
            self.assoc_proj = None

        # experience retrieval ("episodic" slots), written at runtime
        self.episodic_proj = nn.Linear(self.d_h, self.d_h, bias=False) if self.use_episodic else None
        self._ep: dict[str, torch.Tensor] | None = None

        # hippocampus -> cortex: readout and identity-preserving gate
        self.out_proj = nn.Linear(self.d_h, d_model)
        self.gate = nn.Parameter(torch.full((d_model,), float(hippo_cfg.gate_init)))

        self.last_relationship_weights: torch.Tensor | None = None

    # -- cortex taps & relationship learning -------------------------------
    def fuse_taps(self, taps: dict[int, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Project each tapped depth and fuse them with learned relationship weights.

        Returns `fused` (B, T, d_h) and `weights` (B, T, n_taps) summing to 1.
        """
        projected = []
        for depth, proj in zip(self.tap_depths, self.tap_proj):
            if depth not in taps:
                raise KeyError(f"tap depth {depth} missing from cortex taps")
            projected.append(proj(taps[depth]))
        stacked = torch.stack(projected, dim=2)  # (B, T, L, d_h)
        scores = torch.cat(
            [score(p) for p, score in zip(projected, self.tap_score)], dim=-1
        )  # (B, T, L)
        weights = torch.softmax(scores.float(), dim=-1).to(stacked.dtype)
        fused = (weights.unsqueeze(-1) * stacked).sum(dim=2)  # (B, T, d_h)
        self.last_relationship_weights = weights.detach()
        return fused, weights

    # -- associative memory -------------------------------------------------
    def read_associative(self, query: torch.Tensor) -> torch.Tensor:
        """Soft retrieval from the learned associative slots (cosine attention)."""
        q = F.normalize(query, dim=-1)
        k = F.normalize(self.assoc_keys, dim=-1)
        logits = torch.matmul(q, k.t()) * math.sqrt(self.d_h)
        weights = torch.softmax(logits.float(), dim=-1).to(query.dtype)
        return torch.matmul(weights, self.assoc_values)

    # -- episodic memory (runtime-written experience store) ------------------
    def reset_episodic(
        self, batch_size: int, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> None:
        """Clear the episodic store and allocate an empty store for `batch_size` streams."""
        if not self.use_episodic:
            self._ep = None
            return
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        device = device if device is not None else self.gate.device
        dtype = dtype if dtype is not None else self.gate.dtype
        self._ep = {
            "keys": torch.zeros(batch_size, 0, self.d_h, device=device, dtype=dtype),
            "values": torch.zeros(batch_size, 0, self.d_h, device=device, dtype=dtype),
        }

    def clear_episodic(self) -> None:
        self._ep = None

    @property
    def episodic_count(self) -> int:
        return 0 if self._ep is None else int(self._ep["keys"].size(1))

    def write_experiences(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Append experience codes to the episodic store.

        keys / values: (B, S, d_h) where B is the number of streams and S the
        number of experiences appended in this call. Stores are per stream.
        Gradients flow through stored codes within the current graph so the
        key/value encoders are trained by later retrieval.
        """
        if not self.use_episodic:
            raise RuntimeError("episodic memory is disabled (hippocampus.use_episodic=false)")
        if keys.dim() != 3 or values.shape != keys.shape:
            raise ValueError(
                f"write_experiences expects keys/values of shape (B, S, d_h), got "
                f"{tuple(keys.shape)} and {tuple(values.shape)}"
            )
        if keys.size(-1) != self.d_h:
            raise ValueError(f"expected d_h={self.d_h}, got {keys.size(-1)}")
        if self._ep is None:
            self.reset_episodic(keys.size(0), device=keys.device, dtype=keys.dtype)
        if self._ep["keys"].size(0) != keys.size(0):
            raise ValueError(
                f"batch size {keys.size(0)} does not match episodic store batch "
                f"{self._ep['keys'].size(0)}; call reset_episodic first"
            )
        new_count = self._ep["keys"].size(1) + keys.size(1)
        if new_count > self.n_slots:
            raise RuntimeError(
                f"episodic memory capacity exceeded: {new_count} > n_slots={self.n_slots}"
            )
        self._ep = {
            "keys": torch.cat([self._ep["keys"], keys], dim=1),
            "values": torch.cat([self._ep["values"], values], dim=1),
        }

    def read_episodic(
        self, query: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Soft retrieval from the episodic store, per stream.

        query: (B, Q, d_h) or (B, d_h). Returns (read, weights) shaped (B, Q, d_h)
        / (B, Q, C), or (None, None) when no experiences have been written.
        """
        ep = self._ep
        if ep is None or ep["keys"].size(1) == 0:
            return None, None
        squeeze = query.dim() == 2
        q = query.unsqueeze(1) if squeeze else query
        if q.size(0) != ep["keys"].size(0):
            raise ValueError("query batch size does not match episodic store batch size")
        qn = F.normalize(q, dim=-1)
        kn = F.normalize(ep["keys"], dim=-1)
        logits = torch.einsum("bqd,bcd->bqc", qn, kn) * math.sqrt(self.d_h)
        weights = torch.softmax(logits.float(), dim=-1).to(q.dtype)
        read = torch.einsum("bqc,bcd->bqd", weights, ep["values"])
        if squeeze:
            return read.squeeze(1), weights.squeeze(1)
        return read, weights

    def retrieve(self, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Combine associative and episodic reads into a hippocampal code."""
        read: torch.Tensor | torch._C.TensorBase = 0
        ep_weights: torch.Tensor | None = None
        if self.use_associative:
            read = read + self.assoc_proj(self.read_associative(query))
        if self.use_episodic:
            ep_read, ep_weights = self.read_episodic(query)
            if ep_read is not None:
                read = read + self.episodic_proj(ep_read)
        if isinstance(read, int):  # pragma: no cover - both paths disabled
            read = torch.zeros_like(query)
        return read, ep_weights

    def feedback(self, read: torch.Tensor) -> torch.Tensor:
        """Map a hippocampal code to a cortex-space residual through the zero-init gate."""
        return self.gate * self.out_proj(read)

    # -- episodic state inspection / persistence ----------------------------
    def episodic_state(self) -> dict[str, torch.Tensor] | None:
        """Detached CPU copy of the episodic store (for saving / restoring experience state)."""
        if self._ep is None:
            return None
        return {
            "keys": self._ep["keys"].detach().cpu().clone(),
            "values": self._ep["values"].detach().cpu().clone(),
        }

    def load_episodic_state(self, state: dict[str, torch.Tensor]) -> None:
        keys = state["keys"].detach().to(device=self.gate.device, dtype=self.gate.dtype)
        values = state["values"].detach().to(device=self.gate.device, dtype=self.gate.dtype)
        if keys.dim() != 3 or values.shape != keys.shape or keys.size(-1) != self.d_h:
            raise ValueError(
                f"invalid episodic state shapes: keys {tuple(keys.shape)}, values {tuple(values.shape)}"
            )
        if keys.size(1) > self.n_slots:
            raise ValueError(
                f"episodic state holds {keys.size(1)} entries, capacity is {self.n_slots}"
            )
        self._ep = {"keys": keys, "values": values}

    def relationship_summary(self) -> dict | None:
        w = self.last_relationship_weights
        if w is None:
            return None
        flat = w.reshape(-1, w.size(-1)).float().mean(dim=0)
        return {
            "tap_depths": list(self.tap_depths),
            "mean_weights": {str(d): float(v) for d, v in zip(self.tap_depths, flat)},
        }


class HippocampalLM(nn.Module):
    """Cortex + separate hippocampus, with identity-preserving feedback."""

    def __init__(self, model_cfg: ModelConfig, hippo_cfg: HippocampusConfig) -> None:
        super().__init__()
        if not hippo_cfg.enabled:
            raise ValueError("HippocampalLM requires hippocampus.enabled=true")
        self.model_config = model_cfg
        self.hippocampus_config = hippo_cfg
        self.cortex = TransformerLM(model_cfg)
        self.hippocampus = Hippocampus(model_cfg, hippo_cfg)

    # -- shared helpers ------------------------------------------------------
    def _tap_and_fuse(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        h, taps = self.cortex.encode(idx, tap_depths=self.hippocampus.tap_depths)
        fused, weights = self.hippocampus.fuse_taps(taps)
        return h, fused, {"relationship_weights": weights}

    def _logits_from_hidden(self, h: torch.Tensor) -> torch.Tensor:
        return self.cortex.lm_head(self.cortex.norm(h))

    # -- per-token language-model path ---------------------------------------
    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """LM path: hippocampal read at every position, fed back as a residual."""
        h, fused, _ = self._tap_and_fuse(idx)
        query = self.hippocampus.query_net(fused)
        read, _ = self.hippocampus.retrieve(query)
        h = h + self.hippocampus.feedback(read)
        logits = self._logits_from_hidden(h)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    # -- episodic retrieval path --------------------------------------------
    def encode_experiences(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode experience sequences.

        idx: (N, 2) with tokens [key, value]. Returns key codes and value codes
        each (N, d_h). The key code is read from the key-token position; the
        value code from the value-token position (which has seen key and value).
        """
        if idx.dim() != 2 or idx.size(1) != 2:
            raise ValueError(f"encode_experiences expects (N, 2) sequences, got {tuple(idx.shape)}")
        _, fused, _ = self._tap_and_fuse(idx)
        key_code = self.hippocampus.key_net(fused[:, 0])
        value_code = self.hippocampus.value_net(fused[:, 1])
        return key_code, value_code

    def reset_episodic(
        self, batch_size: int, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> None:
        self.hippocampus.reset_episodic(batch_size, device=device, dtype=dtype)

    def write_experiences(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        self.hippocampus.write_experiences(keys, values)

    def encode_queries(self, idx: torch.Tensor) -> torch.Tensor:
        """Encode query sequences [<query>, key] (N, 2) into query codes (N, d_h)."""
        if idx.dim() != 2 or idx.size(1) != 2:
            raise ValueError(f"encode_queries expects (N, 2) sequences, got {tuple(idx.shape)}")
        _, fused, _ = self._tap_and_fuse(idx)
        return self.hippocampus.query_net(fused[:, 1])

    def query_with_feedback(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Answer queries [<query>, key] (N, 2) using episodic retrieval.

        The retrieved hippocampal code is fed back only at the last position.
        """
        if idx.dim() != 2 or idx.size(1) != 2:
            raise ValueError(f"query_with_feedback expects (N, 2) sequences, got {tuple(idx.shape)}")
        h, fused, _ = self._tap_and_fuse(idx)
        query = self.hippocampus.query_net(fused[:, 1])  # (N, d_h)
        ep = self.hippocampus._ep
        n_streams = 0 if ep is None else int(ep["keys"].size(0))
        if n_streams > 0 and query.size(0) != n_streams and query.size(0) % n_streams == 0:
            # Queries are flattened over (stream, query); retrieve per stream.
            per_stream = query.size(0) // n_streams
            read_3d, _ = self.hippocampus.retrieve(query.reshape(n_streams, per_stream, -1))
            read = read_3d.reshape(query.size(0), -1)
        else:
            read, _ = self.hippocampus.retrieve(query)
        feedback = self.hippocampus.feedback(read)  # (N, d_model)
        h = torch.cat([h[:, :-1], h[:, -1:] + feedback.unsqueeze(1)], dim=1)
        logits = self._logits_from_hidden(h)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits[:, -1, :].float(), targets)
        return logits, loss

    # -- parameter groups / cortex protection --------------------------------
    def cortex_parameters(self):
        return self.cortex.parameters()

    def hippocampus_parameters(self):
        return self.hippocampus.parameters()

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

    def hippocampus_stats(self) -> dict:
        weights = getattr(self.hippocampus, "last_relationship_weights", None)
        stats: dict = {
            "gate_abs_mean": float(self.hippocampus.gate.detach().abs().mean().cpu()),
            "gate_abs_max": float(self.hippocampus.gate.detach().abs().max().cpu()),
            "tap_depths": list(self.hippocampus.tap_depths),
        }
        if weights is not None:
            flat = weights.reshape(-1, weights.size(-1)).float().mean(dim=0)
            stats["relationship_mean"] = {
                str(d): float(v) for d, v in zip(self.hippocampus.tap_depths, flat)
            }
        return stats

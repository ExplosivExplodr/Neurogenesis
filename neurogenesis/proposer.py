"""Hippocampus-based structural proposal (Phase 4).

The proposer is the hippocampal component of Phase 4's structural plasticity: it
reads cortical representations at every base-layer boundary through the Phase 2
`Hippocampus` tap-fusion machinery, measures how much each boundary changes the
representation (cortical update magnitude), and ranks candidate structural
changes `(module_type, after_base_depth)`:

    score(type, depth) = demand(depth) * type_factor(type) * depth_factor(depth)

- `demand(depth)` is the normalised product of the hippocampus' relationship
  weight for that tap and the boundary's relative hidden-state update magnitude.
- `type_factor` starts from the configured `type_prior` and is multiplied by
  one plus the mean relative gain previously accepted for that module type.
- `depth_factor` is the analogous outcome-based multiplier per boundary.

The proposer only proposes; whether a proposal becomes permanent is decided by
`neurogenesis.structural.ArchitectureManager` validation (improvement threshold,
budget caps, cortex-intact check) with rollback on rejection.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .config import HippocampusConfig, ModelConfig, StructuralConfig
from .model.hippocampus import Hippocampus


@dataclass(frozen=True)
class Proposal:
    module_type: str
    after_base_depth: int
    score: float
    demand: float
    rationale: dict

    def to_dict(self) -> dict:
        return {
            "module_type": self.module_type,
            "after_base_depth": int(self.after_base_depth),
            "score": float(self.score),
            "demand": float(self.demand),
            "rationale": self.rationale,
        }


class HippocampalProposer(nn.Module):
    """Ranks candidate structural changes using hippocampal tap analysis + outcomes."""

    def __init__(self, model_cfg: ModelConfig, struct_cfg: StructuralConfig) -> None:
        super().__init__()
        if not struct_cfg.enabled:
            raise ValueError("HippocampalProposer requires structural.enabled=true")
        self.model_config = model_cfg
        self.allowed_types = list(struct_cfg.allowed_types)
        self.candidate_depths = (
            list(struct_cfg.candidate_depths)
            if struct_cfg.candidate_depths is not None
            else list(range(-1, model_cfg.n_layers))
        )
        self.type_prior = {
            t: float(struct_cfg.type_prior.get(t, 0.5)) for t in self.allowed_types
        }
        # Phase 2 hippocampal network used to read the cortex at every base depth.
        self.hippocampus = Hippocampus(
            model_cfg,
            HippocampusConfig(
                enabled=True,
                tap_depths=list(range(model_cfg.n_layers)),
                d_h=min(32, model_cfg.d_model),
                n_slots=4,
                n_assoc=4,
                use_episodic=False,
                use_associative=True,
                gate_init=0.0,
            ),
        )
        self.type_gains: dict[str, list[float]] = {t: [] for t in self.allowed_types}
        self.depth_gains: dict[int, list[float]] = {d: [] for d in self.candidate_depths}
        self.outcomes: list[dict] = []

    # -- hippocampal profiling ---------------------------------------------
    def profile(self, model: nn.Module, probe_idx: torch.Tensor) -> dict:
        """Measure per-boundary demand on `probe_idx` using the cortex and hippocampus."""
        if not hasattr(model, "cortex"):
            raise TypeError("HippocampalProposer requires a model with a .cortex TransformerLM")
        cortex = model.cortex
        n_layers = self.model_config.n_layers
        was_training = model.training
        model.eval()
        self.hippocampus.to(probe_idx.device)
        try:
            with torch.no_grad():
                _, taps = cortex.encode(probe_idx, tap_depths=list(range(n_layers)))
                self.hippocampus.clear_episodic()
                _, rel_weights = self.hippocampus.fuse_taps(taps)  # (B, T, L)
                relationship = rel_weights.float().mean(dim=(0, 1)).cpu().to(probe_idx.device)  # per base depth
                emb = cortex.tok_emb(probe_idx)
                updates = []
                prev = emb
                for depth in range(n_layers):
                    cur = taps[depth]
                    rel = (cur - prev).norm(dim=-1) / prev.norm(dim=-1).clamp_min(1e-6)
                    updates.append(float(rel.mean().item()))
                    prev = cur
        finally:
            model.train(was_training)

        boundary = {}
        for slot in self.candidate_depths:
            if slot == -1:
                boundary[slot] = updates[0]
            elif slot < n_layers - 1:
                boundary[slot] = updates[slot + 1]
            else:
                boundary[slot] = sum(updates) / len(updates)

        raw = {}
        for slot in self.candidate_depths:
            depth_index = max(0, min(n_layers - 1, slot))
            raw[slot] = float(relationship[depth_index].item()) * (0.25 + boundary[slot])
        total = sum(raw.values())
        if total <= 0:
            demand = {slot: 1.0 / len(raw) for slot in raw}
        else:
            demand = {slot: v / total for slot, v in raw.items()}
        return {
            "relationship_weights": {
                str(d): float(relationship[d].item()) for d in range(n_layers)
            },
            "boundary_updates": {str(slot): float(boundary[slot]) for slot in boundary},
            "demand": {str(slot): float(demand[slot]) for slot in demand},
        }

    # -- proposal ranking ---------------------------------------------------
    def type_factor(self, module_type: str) -> float:
        gains = self.type_gains.get(module_type, [])
        positive = [g for g in gains if g > 0]
        return self.type_prior[module_type] * (1.0 + (sum(positive) / len(positive) if positive else 0.0))

    def depth_factor(self, slot: int) -> float:
        gains = self.depth_gains.get(slot, [])
        positive = [g for g in gains if g > 0]
        return 1.0 + (sum(positive) / len(positive) if positive else 0.0)

    def propose(
        self,
        model: nn.Module,
        probe_idx: torch.Tensor,
        rejected: set[tuple[str, int]] | None = None,
    ) -> list[Proposal]:
        """Rank all not-rejected candidate structural changes (best first)."""
        rejected = rejected or set()
        profile = self.profile(model, probe_idx)
        proposals: list[Proposal] = []
        for slot in self.candidate_depths:
            demand = float(profile["demand"][str(slot)])
            for type_index, module_type in enumerate(self.allowed_types):
                if (module_type, slot) in rejected:
                    continue
                tf = self.type_factor(module_type)
                df = self.depth_factor(slot)
                score = demand * tf * df
                proposals.append(
                    Proposal(
                        module_type=module_type,
                        after_base_depth=int(slot),
                        score=float(score),
                        demand=demand,
                        rationale={
                            "relationship_weights": profile["relationship_weights"],
                            "boundary_updates": profile["boundary_updates"],
                            "demand": demand,
                            "type_factor": float(tf),
                            "type_prior": float(self.type_prior[module_type]),
                            "depth_factor": float(df),
                            "type_index": type_index,
                        },
                    )
                )
        proposals.sort(
            key=lambda p: (
                -p.score,
                self.allowed_types.index(p.module_type),
                p.after_base_depth,
            )
        )
        return proposals

    def record_outcome(self, proposal: Proposal, relative_improvement: float, accepted: bool) -> None:
        self.type_gains.setdefault(proposal.module_type, []).append(float(relative_improvement))
        self.depth_gains.setdefault(int(proposal.after_base_depth), []).append(float(relative_improvement))
        self.outcomes.append(
            {
                "module_type": proposal.module_type,
                "after_base_depth": int(proposal.after_base_depth),
                "relative_improvement": float(relative_improvement),
                "accepted": bool(accepted),
            }
        )

    def stats(self) -> dict:
        return {
            "relationships_seen": len(self.outcomes),
            "type_gains": {k: list(v) for k, v in self.type_gains.items()},
            "depth_gains": {str(k): list(v) for k, v in self.depth_gains.items()},
            "type_prior": dict(self.type_prior),
            "candidate_depths": list(self.candidate_depths),
            "allowed_types": list(self.allowed_types),
        }

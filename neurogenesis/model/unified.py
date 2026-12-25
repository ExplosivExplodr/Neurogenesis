"""Unified plasticity model (Phase 6.1).

`UnifiedLM` composes every previously implemented subsystem in one model while
keeping their namespaces separate and each subsystem's identity-preserving
contracts intact:

    cortex.*        TransformerLM (Phase 1)
    memory.*        Phase 1 gated slot-memory layers (`memory.depths`)
    hippocampus.*   Phase 2 hippocampus: tap fusion, associative memory,
                    episodic store, gated LM feedback
    fast.*          Phase 3 fast-weight memory layers (`fast_weights.depths`)
    extra.*         Phase 4 structural modules interleaved with the base blocks
                    (`stack`: `base:<k>` / `extra:<id>`), created with
                    `make_structural_module`
    moe.*           Phase 5 mixture-of-experts layers with hippocampal/MLP
                    routers and identity-preserving experts

Forward order at a base-layer boundary (depth `k`, or `-1` on embeddings):

    [cortex block k] -> fast weight [k] -> memory layer [k]
        -> structural extras attached after base k -> MoE layer [k]

`cortex.encode()` still works for the plain cortex; `UnifiedLM` additionally
collects post-boundary taps for the global hippocampus. Everything from Phase 1
to Phase 6.1 can be loaded/constructed independently; `Config.validate` only
lifts the single-subsystem mutual exclusions when `unified.enabled=true`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import Config, HippocampusConfig, MemoryConfig, ModelConfig, StructuralConfig
from .fast_weights import FastWeightMemory
from .hippocampus import Hippocampus
from .memory import MemoryLayer
from .moe import (
    MoELayer,
    count_expert_params,
    restore_moe_expert,
    serialize_moe_expert,
)
from .structural import ExpandableLM, make_structural_module, module_uses_rope
from .transformer import TransformerLM


class UnifiedLM(ExpandableLM):
    """Cortex + optional hippocampus, fast weights, memory, structural extras and MoE."""

    def __init__(self, cfg: Config, *, create_initial: bool = True) -> None:
        model_cfg = cfg.model
        struct_cfg = cfg.structural if cfg.structural is not None else StructuralConfig(enabled=True)
        super().__init__(model_cfg, struct_cfg)
        self.full_config = cfg
        self.hippocampus_config = cfg.hippocampus
        self.fast_weights_config = cfg.fast_weights
        self.memory_config = cfg.memory
        self.moe_config = cfg.moe

        # Phase 2 hippocampus (global LM/associative/episodic network).
        if cfg.hippocampus.enabled:
            self.hippocampus = Hippocampus(model_cfg, cfg.hippocampus)
        else:
            self.hippocampus = None

        # Phase 3 fast-weight layers.
        self.fast_depths = list(cfg.fast_weights.depths) if cfg.fast_weights.enabled else []
        self._fast_slot = {depth: slot for slot, depth in enumerate(self.fast_depths)}
        self.fast = nn.ModuleList(
            [
                FastWeightMemory(
                    model_cfg.d_model,
                    d_k=cfg.fast_weights.d_k,
                    decay_init=cfg.fast_weights.decay_init,
                    gate_init=cfg.fast_weights.gate_init,
                    init_std=cfg.fast_weights.init_std,
                )
                for _ in self.fast_depths
            ]
        )

        # Phase 1 memory layers.
        self.memory_depths = list(cfg.memory.depths) if cfg.memory.enabled else []
        self._memory_slot = {depth: slot for slot, depth in enumerate(self.memory_depths)}
        self.memory = nn.ModuleList(
            [MemoryLayer(model_cfg, cfg.memory) for _ in self.memory_depths]
        )

        # Phase 5 MoE layers.
        self.moe = nn.ModuleDict()
        if cfg.moe.enabled:
            for depth in sorted(cfg.moe.depths):
                lid = f"d{depth}"
                if lid in self.moe:
                    raise ValueError(f"duplicate MoE layer id {lid!r}")
                self.moe[lid] = MoELayer(
                    lid, depth, model_cfg, cfg.moe, create_initial=create_initial
                )
        self._routing_override: dict[str, str] | None = None
        self._forced_gate_mask: torch.Tensor | None = None
        self._extras_cache_key: tuple[str, ...] | None = None
        self._extras_cache: dict[int, list[str]] | None = None
        self.last_aux_loss = torch.zeros(())
        self.last_routing: dict[str, dict] = {}
        self.last_hippocampus_relationship: torch.Tensor | None = None

    # -- architecture bookkeeping ------------------------------------------
    def architecture(self) -> dict:
        return {
            "stack": list(self.stack),
            "extras": {mid: {"kind": self._kinds[mid]} for mid in self.extra.keys()},
            "moe": {
                lid: {
                    "depth": int(layer.depth),
                    "experts": [serialize_moe_expert(layer, eid) for eid in layer.expert_order],
                }
                for lid, layer in self.moe.items()
            },
            "subsystems": {
                "memory": bool(self.memory_config.enabled),
                "hippocampus": bool(self.hippocampus_config.enabled),
                "fast_weights": bool(self.fast_weights_config.enabled),
                "structural": bool(self.full_config.structural.enabled),
                "moe": bool(self.moe_config.enabled),
            },
        }

    @classmethod
    def from_architecture(cls, cfg: Config, arch: dict) -> "UnifiedLM":
        if not isinstance(arch, dict):
            raise ValueError("unified architecture must be a mapping")
        stack = arch.get("stack")
        extras = arch.get("extras", {})
        if not isinstance(stack, list) or not isinstance(extras, dict):
            raise ValueError("architecture must contain a 'stack' list and 'extras' mapping")
        model = cls(cfg, create_initial=False)
        model._validate_architecture({"stack": stack, "extras": extras})
        for token in stack:
            if token.startswith("extra:"):
                mid = token.split(":", 1)[1]
                kind = extras[mid]["kind"]
                model.extra[mid] = make_structural_module(kind, cfg.model, cfg.structural)
                model._kinds[mid] = kind
        model.stack = list(stack)
        nums = [int(m[1:]) for m in extras if m.startswith("m") and m[1:].isdigit()]
        model._module_counter = max(nums) + 1 if nums else 0

        moe_spec = arch.get("moe", {})
        if not isinstance(moe_spec, dict):
            raise ValueError("unified architecture 'moe' must be a mapping")
        if set(moe_spec) != set(model.moe.keys()):
            raise ValueError(
                f"architecture MoE layers {sorted(moe_spec)} do not match configured "
                f"depths {sorted(model.moe.keys())}"
            )
        for lid, layer in model.moe.items():
            # IDs are local to a layer: d-1.e0 and d0.e0 are distinct experts.
            seen_ids: set[str] = set()
            spec = moe_spec[lid]
            if not isinstance(spec, dict) or "experts" not in spec:
                raise ValueError(f"architecture MoE layer {lid!r} must contain 'experts'")
            if "depth" in spec and int(spec["depth"]) != layer.depth:
                raise ValueError(f"architecture MoE layer {lid!r} depth mismatch")
            experts = spec["experts"]
            if not isinstance(experts, list) or not experts:
                raise ValueError(f"architecture MoE layer {lid!r} needs at least one expert")
            for item in experts:
                if not isinstance(item, dict) or "id" not in item or "kind" not in item:
                    raise ValueError("each expert entry needs 'id' and 'kind'")
                eid = str(item["id"])
                if eid in seen_ids:
                    raise ValueError(f"duplicate expert id {eid!r} in architecture")
                seen_ids.add(eid)
                restore_moe_expert(layer, item)
        return model

    # -- structural helpers --------------------------------------------------
    def _extras_by_depth(self) -> dict[int, list[str]]:
        key = tuple(self.stack)
        if self._extras_cache_key == key and self._extras_cache is not None:
            return self._extras_cache
        mapping: dict[int, list[str]] = {-1: []}
        for k in range(self.model_config.n_layers):
            mapping[k] = []
        current = -1
        for token in self.stack:
            if token.startswith("base:"):
                current = int(token.split(":", 1)[1])
            elif token.startswith("extra:"):
                mapping.setdefault(current, []).append(token.split(":", 1)[1])
        self._extras_cache_key = key
        self._extras_cache = mapping
        return mapping

    # -- MoE expert edits / routing overrides --------------------------------
    def add_expert(
        self,
        layer_id: str,
        kind: str,
        expert_id: str | None = None,
        *,
        replay_head: bool = False,
        **kwargs,
    ) -> str:
        if layer_id not in self.moe:
            raise KeyError(f"unknown MoE layer {layer_id!r}; have {sorted(self.moe.keys())}")
        if kind not in self.moe_config.allowed_kinds:
            raise ValueError(
                f"expert kind {kind!r} not in allowed_kinds {self.moe_config.allowed_kinds}"
            )
        return self.moe[layer_id].add_expert(
            kind, expert_id=expert_id, replay_head=replay_head, **kwargs
        )

    def remove_expert(self, layer_id: str, expert_id: str) -> nn.Module:
        if layer_id not in self.moe:
            raise KeyError(f"unknown MoE layer {layer_id!r}")
        return self.moe[layer_id].remove_expert(expert_id)

    def set_routing_override(self, mapping: dict[str, str] | None) -> None:
        if mapping is None:
            self._routing_override = None
            return
        validated: dict[str, str] = {}
        for lid, eid in mapping.items():
            if lid not in self.moe:
                raise KeyError(f"unknown MoE layer {lid!r}")
            if eid not in self.moe[lid].experts:
                raise KeyError(f"unknown expert {eid!r} in layer {lid!r}")
            validated[str(lid)] = str(eid)
        self._routing_override = validated

    def set_forced_gate_mask(self, mask: torch.Tensor | None) -> None:
        if mask is not None and mask.dim() != 2:
            raise ValueError("forced gate mask must have shape (B, T)")
        self._forced_gate_mask = mask

    def clear_routing_override(self) -> None:
        self._routing_override = None
        self._forced_gate_mask = None

    # -- parameter views -----------------------------------------------------
    def cortex_parameters(self):
        return self.cortex.parameters()

    def hippocampus_parameters(self):
        if self.hippocampus is None:
            return iter(())
        return self.hippocampus.parameters()

    def fast_parameters(self, depth: int | None = None):
        if depth is None:
            return self.fast.parameters()
        if depth not in self._fast_slot:
            raise KeyError(f"no fast-weight layer at depth {depth}")
        return self.fast[self._fast_slot[depth]].parameters()

    def memory_parameters(self, depth: int | None = None):
        if depth is None:
            return self.memory.parameters()
        if depth not in self._memory_slot:
            raise KeyError(f"no memory layer at depth {depth}")
        return self.memory[self._memory_slot[depth]].parameters()

    def extra_parameters(self, module_id: str | None = None):
        if module_id is None:
            return self.extra.parameters()
        return self.extra[module_id].parameters()

    def moe_parameters(self):
        return self.moe.parameters()

    def router_parameters(self):
        params = []
        for layer in self.moe.values():
            params.extend(layer.router_parameters())
        return params

    def expert_parameters(self, layer_id: str | None = None, expert_id: str | None = None):
        if layer_id is not None:
            if layer_id not in self.moe:
                raise KeyError(f"unknown MoE layer {layer_id!r}")
            return self.moe[layer_id].expert_params(expert_id)
        params = []
        for layer in self.moe.values():
            params.extend(layer.expert_params())
        return params

    def parameter_report(self) -> dict:
        names = {
            "cortex": 0,
            "memory": 0,
            "hippocampus": 0,
            "fast_weights": 0,
            "structural": 0,
            "moe": 0,
        }
        for name, p in self.named_parameters():
            n = p.numel()
            if name.startswith("memory."):
                names["memory"] += n
            elif name.startswith("hippocampus."):
                names["hippocampus"] += n
            elif name.startswith("fast."):
                names["fast_weights"] += n
            elif name.startswith("extra."):
                names["structural"] += n
            elif name.startswith("moe."):
                names["moe"] += n
            else:
                names["cortex"] += n
        names["total"] = int(sum(p.numel() for p in self.parameters()))
        return names

    def expert_stats(self) -> dict:
        layers: dict[str, dict] = {}
        total_experts = 0
        total_routers = 0
        for lid, layer in self.moe.items():
            experts = {
                eid: {"kind": layer.expert_kinds[eid], "params": count_expert_params(mod)}
                for eid, mod in layer.experts.items()
            }
            e_params = sum(v["params"] for v in experts.values())
            r_params = int(sum(p.numel() for p in layer.router.parameters()))
            total_experts += e_params
            total_routers += r_params
            layers[lid] = {
                "depth": int(layer.depth),
                "experts": experts,
                "expert_params": e_params,
                "router_params": r_params,
            }
        return {
            "layers": layers,
            "expert_params": total_experts,
            "router_params": total_routers,
        }

    # -- cortex protection ---------------------------------------------------
    def load_cortex_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        super().load_cortex_state_dict(state_dict)

    # -- forward backbone ----------------------------------------------------
    def _backbone(
        self,
        idx: torch.Tensor,
        *,
        force_experts: dict[str, str] | None = None,
        logit_deltas: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        cortex = self.cortex
        if idx.size(1) > self.model_config.max_seq_len:
            raise ValueError(
                f"sequence length {idx.size(1)} exceeds max_seq_len {self.model_config.max_seq_len}"
            )
        cos, sin = cortex.rope_cos, cortex.rope_sin
        x = cortex.tok_emb(idx)
        taps: dict[int, torch.Tensor] = {-1: x}
        self.last_routing = {}
        aux_total: torch.Tensor | None = None
        override_map = force_experts if force_experts is not None else self._routing_override
        if override_map is not None:
            for lid, eid in override_map.items():
                if lid not in self.moe:
                    raise KeyError(f"unknown MoE layer {lid!r}")
                if eid not in self.moe[lid].experts:
                    raise KeyError(f"unknown expert {eid!r} in MoE layer {lid!r}")
        extras = self._extras_by_depth()

        def apply_moe(lid: str, hidden: torch.Tensor) -> torch.Tensor:
            nonlocal aux_total
            if lid not in self.moe:
                return hidden
            layer = self.moe[lid]
            forced = override_map.get(lid) if override_map else None
            out, _, aux = layer(
                hidden,
                cos,
                sin,
                taps,
                force_expert=forced,
                force_gate_mask=self._forced_gate_mask if forced is not None else None,
                logit_deltas=logit_deltas,
            )
            aux_total = aux if aux_total is None else aux_total + aux
            self.last_routing[lid] = {
                "gates": layer.last_gates,
                "expert_order": list(layer.expert_order),
            }
            return out

        # Depth -1 boundary: embeddings -> fast -> structural extras -> MoE.
        slot = self._fast_slot.get(-1)
        if slot is not None:
            x = self.fast[slot](x)
        for mid in extras.get(-1, []):
            x = self._forward_extra(self.extra[mid], x, cos, sin)
        taps[-1] = x
        x = apply_moe("d-1", x)
        taps[-1] = x

        # Base blocks and their boundaries.
        for depth, block in enumerate(cortex.blocks):
            x = block(x, cos, sin)
            slot = self._fast_slot.get(depth)
            if slot is not None:
                x = self.fast[slot](x)
            slot = self._memory_slot.get(depth)
            if slot is not None:
                x = self.memory[slot](x)
            for mid in extras.get(depth, []):
                x = self._forward_extra(self.extra[mid], x, cos, sin)
            taps[depth] = x
            x = apply_moe(f"d{depth}", x)
            taps[depth] = x
        self.last_aux_loss = (
            aux_total if aux_total is not None else torch.zeros((), device=x.device, dtype=x.dtype)
        )
        return x, taps

    def _hippocampus_fused(
        self, taps: dict[int, torch.Tensor]
    ) -> torch.Tensor | None:
        if self.hippocampus is None:
            return None
        needed: dict[int, torch.Tensor] = {}
        for depth in self.hippocampus.tap_depths:
            if depth not in taps:
                raise KeyError(f"hippocampus tap depth {depth} missing from model taps")
            needed[depth] = taps[depth]
        fused, weights = self.hippocampus.fuse_taps(needed)
        self.last_hippocampus_relationship = weights.detach()
        return fused

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        force_experts: dict[str, str] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        logit_deltas: list[torch.Tensor] = []
        x, taps = self._backbone(idx, force_experts=force_experts, logit_deltas=logit_deltas)
        fused = self._hippocampus_fused(taps)
        if self.hippocampus is not None and fused is not None:
            query = self.hippocampus.query_net(fused)
            read, _ = self.hippocampus.retrieve(query)
            x = x + self.hippocampus.feedback(read)
        x = self.cortex.norm(x)
        logits = self.cortex.lm_head(x)
        for delta in logit_deltas:
            logits = logits + delta.to(logits.dtype)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    # -- episodic path (mirrors HippocampalLM) -----------------------------
    def _require_hippocampus(self) -> Hippocampus:
        if self.hippocampus is None:
            raise RuntimeError("model has no global hippocampus (hippocampus.enabled=false)")
        return self.hippocampus

    def reset_episodic(
        self, batch_size: int, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> None:
        self._require_hippocampus().reset_episodic(batch_size, device=device, dtype=dtype)

    def clear_episodic(self) -> None:
        if self.hippocampus is not None:
            self.hippocampus.clear_episodic()

    def encode_experiences(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hippocampus = self._require_hippocampus()
        if idx.dim() != 2 or idx.size(1) != 2:
            raise ValueError(f"encode_experiences expects (N, 2) sequences, got {tuple(idx.shape)}")
        _, taps = self._backbone(idx)
        fused = self._hippocampus_fused(taps)
        assert fused is not None
        key_code = hippocampus.key_net(fused[:, 0])
        value_code = hippocampus.value_net(fused[:, 1])
        return key_code, value_code

    def write_experiences(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        self._require_hippocampus().write_experiences(keys, values)

    def encode_queries(self, idx: torch.Tensor) -> torch.Tensor:
        hippocampus = self._require_hippocampus()
        if idx.dim() != 2 or idx.size(1) != 2:
            raise ValueError(f"encode_queries expects (N, 2) sequences, got {tuple(idx.shape)}")
        _, taps = self._backbone(idx)
        fused = self._hippocampus_fused(taps)
        assert fused is not None
        return hippocampus.query_net(fused[:, 1])

    def query_with_feedback(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        hippocampus = self._require_hippocampus()
        if idx.dim() != 2 or idx.size(1) != 2:
            raise ValueError(f"query_with_feedback expects (N, 2) sequences, got {tuple(idx.shape)}")
        logit_deltas: list[torch.Tensor] = []
        hidden, taps = self._backbone(idx, logit_deltas=logit_deltas)
        fused = self._hippocampus_fused(taps)
        assert fused is not None
        query = hippocampus.query_net(fused[:, 1])
        ep = hippocampus._ep
        n_streams = 0 if ep is None else int(ep["keys"].size(0))
        if n_streams > 0 and query.size(0) != n_streams and query.size(0) % n_streams == 0:
            per_stream = query.size(0) // n_streams
            read_3d, _ = hippocampus.retrieve(query.reshape(n_streams, per_stream, -1))
            read = read_3d.reshape(query.size(0), -1)
        else:
            read, _ = hippocampus.retrieve(query)
        feedback = hippocampus.feedback(read)
        hidden = torch.cat([hidden[:, :-1], hidden[:, -1:] + feedback.unsqueeze(1)], dim=1)
        logits = self.cortex.lm_head(self.cortex.norm(hidden))
        for delta in logit_deltas:
            logits = logits + delta.to(logits.dtype)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits[:, -1, :].float(), targets)
        return logits, loss

    # -- stats ---------------------------------------------------------------
    def hippocampus_stats(self) -> dict | None:
        if self.hippocampus is None:
            return None
        stats: dict = {
            "gate_abs_mean": float(self.hippocampus.gate.detach().abs().mean().cpu()),
            "gate_abs_max": float(self.hippocampus.gate.detach().abs().max().cpu()),
            "tap_depths": list(self.hippocampus.tap_depths),
        }
        weights = self.hippocampus.last_relationship_weights
        if weights is not None:
            flat = weights.reshape(-1, weights.size(-1)).float().mean(dim=0)
            stats["relationship_mean"] = {
                str(d): float(v) for d, v in zip(self.hippocampus.tap_depths, flat)
            }
        return stats

    def fast_gate_values(self) -> list[dict]:
        return [
            {"depth": depth, **layer.gate_values()}
            for depth, layer in zip(self.fast_depths, self.fast)
        ]

    def memory_gate_values(self) -> list[dict]:
        return [
            {
                "depth": depth,
                "gate_abs_mean": float(layer.gate.detach().abs().mean().cpu()),
                "gate_abs_max": float(layer.gate.detach().abs().max().cpu()),
            }
            for depth, layer in zip(self.memory_depths, self.memory)
        ]

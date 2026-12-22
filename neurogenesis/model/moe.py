"""Dynamic mixture of experts with hippocampal routing (Phase 5).

`MoELM` wraps a `TransformerLM` cortex and places a gated residual expert
mixture after selected base blocks (`moe.depths`). At a boundary the hidden
state `h` (and the cortex taps up to that depth) drive a router that produces
one independent sigmoid gate per expert:

    delta_i = expert_i(h) - h                 (exactly 0 at insertion)
    y       = h + sum_i gate_i(h, taps) * delta_i

Because gates are independent (not a normalized softmax over the current set),
adding a newly created expert whose residual is zero leaves every existing
expert's contribution and the model output bitwise unchanged. Every expert is
an identity-preserving residual module built by `make_expert` from the Phase 4
module factory (`adapter`, `memory_layer`, `transformer_layer`).

Routing:
- `HippocampalRouter` runs the Phase 2 `Hippocampus` (`fuse_taps` over the
  base-layer taps up to this boundary, learned relationship weights, query
  network, associative read) and scores experts by similarity to learned
  expert key vectors.
- `MLPRouter` is a control ablation that replaces the hippocampal machinery
  with an MLP over the boundary hidden state alone.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import (
    STRUCTURAL_MODULE_TYPES,
    HippocampusConfig,
    MemoryConfig,
    MoEConfig,
    ModelConfig,
)
from .hippocampus import Hippocampus
from .memory import MemoryLayer
from .structural import ExpandableBlock, ResidualAdapter, module_uses_rope
from .transformer import TransformerLM


def make_expert(kind: str, model_cfg: ModelConfig, moe_cfg: MoEConfig) -> nn.Module:
    """Create one identity-preserving residual expert."""
    if kind not in STRUCTURAL_MODULE_TYPES:
        raise ValueError(f"unknown expert kind {kind!r}; allowed: {STRUCTURAL_MODULE_TYPES}")
    if kind == "transformer_layer":
        return ExpandableBlock(model_cfg)
    if kind == "adapter":
        return ResidualAdapter(model_cfg.d_model, moe_cfg.adapter_hidden)
    mem_cfg = MemoryConfig(
        enabled=True,
        depths=[0],
        n_slots=moe_cfg.memory_n_slots,
        d_mem=moe_cfg.memory_d_mem,
        gate_init=0.0,
    )
    return MemoryLayer(model_cfg, mem_cfg)


def count_expert_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


class CausalContextMixer(nn.Module):
    """Small causal context mixer so a router at any depth sees prefix context.

    Combines a causal self-attention residual with a causal prefix-mean residual
    and a previous-token residual (both give direct, easy-to-optimize paths for a
    router at the embedding boundary to notice an earlier domain/instruction
    token, e.g. the marker right before the query position).
    """

    def __init__(self, d_h: int) -> None:
        super().__init__()
        self.d_h = d_h
        self.norm = nn.LayerNorm(d_h)
        self.q = nn.Linear(d_h, d_h, bias=False)
        self.k = nn.Linear(d_h, d_h, bias=False)
        self.v = nn.Linear(d_h, d_h, bias=False)
        self.proj = nn.Linear(d_h, d_h)
        self.mean_proj = nn.Linear(d_h, d_h, bias=False)
        self.prev_proj = nn.Linear(d_h, d_h, bias=False)
        self.prev_norm = nn.LayerNorm(d_h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        xn = self.norm(x)
        q, k, v = self.q(xn), self.k(xn), self.v(xn)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.d_h**-0.5)
        mask = torch.triu(
            torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1
        )
        scores = scores.masked_fill(mask, float("-inf"))
        weights = torch.softmax(scores.float(), dim=-1).to(x.dtype)
        positions = torch.arange(1, t + 1, device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(-1)
        prefix_mean = x.cumsum(dim=1) / positions
        prev = torch.zeros_like(x)
        if t > 1:
            prev[:, 1:] = x[:, :-1]
        return (
            x
            + self.proj(torch.matmul(weights, v))
            + self.mean_proj(prefix_mean)
            + self.prev_proj(self.prev_norm(prev))
        )


class _BaseRouter(nn.Module):
    def __init__(self, model_cfg: ModelConfig, moe_cfg: MoEConfig) -> None:
        super().__init__()
        self.model_config = model_cfg
        self.moe_config = moe_cfg
        self.d_h = int(moe_cfg.router_d_h)
        self.scale = float(self.d_h) ** -0.5
        self.context_mixer = CausalContextMixer(self.d_h)
        # One learned key + bias per expert (associative expert memory).
        self.expert_keys = nn.ParameterDict()
        self.expert_bias = nn.ParameterDict()
        self.replay_heads: set[str] = set()
        self.last_logits: torch.Tensor | None = None
        self.last_query: torch.Tensor | None = None

    def add_expert(self, expert_id: str, *, replay_head: bool = True) -> None:
        if expert_id in self.expert_keys:
            raise ValueError(f"router already has expert {expert_id!r}")
        ref = self.context_mixer.q.weight
        self.expert_keys[expert_id] = nn.Parameter((torch.randn(self.d_h) * 0.02).to(ref))
        # Keep historical controls reproducible. Incremental heads start closed.
        self.expert_bias[expert_id] = nn.Parameter(ref.new_full((), -8.0 if replay_head else 0.0))
        if replay_head:
            self.replay_heads.add(expert_id)

    def remove_expert(self, expert_id: str) -> None:
        if expert_id not in self.expert_keys:
            raise KeyError(f"router has no expert {expert_id!r}")
        del self.expert_keys[expert_id]
        del self.expert_bias[expert_id]
        self.replay_heads.discard(expert_id)

    def _project(self, h: torch.Tensor, taps: dict[int, torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError

    def replay_features(self, taps: dict[int, torch.Tensor]) -> torch.Tensor:
        raise ValueError("incremental gates require the hippocampal router")

    def route(
        self, h: torch.Tensor, taps: dict[int, torch.Tensor], expert_order: list[str]
    ) -> torch.Tensor:
        if not expert_order:
            raise ValueError("cannot route with zero experts")
        query = self.context_mixer(self._project(h, taps))
        # Compute each expert's logit independently so that adding or removing an
        # expert cannot perturb another expert's gate through matmul reduction order.
        prefix = self.replay_features(taps) if self.replay_heads else None
        logits = torch.stack(
            [
                torch.einsum("btd,d->bt", prefix if eid in self.replay_heads else query,
                             self.expert_keys[eid]) * self.scale
                + self.expert_bias[eid]
                for eid in expert_order
            ],
            dim=-1,
        )
        self.last_logits = logits.detach()
        self.last_query = query.detach()
        return logits


class HippocampalRouter(_BaseRouter):
    """Routes experts using Phase 2 hippocampal tap fusion and associative read."""

    def __init__(
        self, model_cfg: ModelConfig, moe_cfg: MoEConfig, tap_depths: list[int]
    ) -> None:
        super().__init__(model_cfg, moe_cfg)
        if not tap_depths:
            raise ValueError("HippocampalRouter requires at least one tap depth")
        self.tap_depths = list(tap_depths)
        self.hippocampus = Hippocampus(
            model_cfg,
            HippocampusConfig(
                enabled=True,
                tap_depths=self.tap_depths,
                d_h=self.d_h,
                n_slots=4,
                n_assoc=int(moe_cfg.router_n_assoc),
                use_episodic=False,
                use_associative=True,
                gate_init=0.0,
            ),
        )
        self.last_relationship_weights: torch.Tensor | None = None

    def _project(self, h: torch.Tensor, taps: dict[int, torch.Tensor]) -> torch.Tensor:
        selected: dict[int, torch.Tensor] = {}
        for depth in self.tap_depths:
            if depth not in taps:
                raise KeyError(f"tap depth {depth} missing from cortex taps")
            selected[depth] = taps[depth]
        fused, relationship = self.hippocampus.fuse_taps(selected)
        self.last_relationship_weights = relationship.detach()
        query = self.hippocampus.query_net(fused)
        read, _ = self.hippocampus.retrieve(query)
        return read

    def replay_features(self, taps: dict[int, torch.Tensor]) -> torch.Tensor:
        # A causal linear readout of the frozen hippocampal tap representation.
        # No task IDs, token offsets or future tokens enter this computation.
        fused, _ = self.hippocampus.fuse_taps(taps)
        return F.layer_norm(fused, (self.d_h,)).cumsum(dim=1)

    def relationship_summary(self) -> dict | None:
        w = self.last_relationship_weights
        if w is None:
            return None
        flat = w.reshape(-1, w.size(-1)).float().mean(dim=0)
        return {
            "tap_depths": list(self.tap_depths),
            "mean_weights": {str(d): float(v) for d, v in zip(self.tap_depths, flat)},
        }


class MLPRouter(_BaseRouter):
    """Control router over the boundary hidden state only (no cortical taps)."""

    def __init__(self, model_cfg: ModelConfig, moe_cfg: MoEConfig) -> None:
        super().__init__(model_cfg, moe_cfg)
        self.mlp = nn.Sequential(
            nn.Linear(model_cfg.d_model, self.d_h),
            nn.GELU(),
            nn.Linear(self.d_h, self.d_h),
        )

    def _project(self, h: torch.Tensor, taps: dict[int, torch.Tensor]) -> torch.Tensor:
        return self.mlp(h)


class MoELayer(nn.Module):
    """Gated residual expert mixture placed after base block `depth`."""

    def __init__(
        self,
        layer_id: str,
        depth: int,
        model_cfg: ModelConfig,
        moe_cfg: MoEConfig,
        *,
        create_initial: bool = True,
    ) -> None:
        super().__init__()
        self.layer_id = str(layer_id)
        self.depth = int(depth)
        self.model_config = model_cfg
        self.moe_config = moe_cfg
        self.experts = nn.ModuleDict()
        self.expert_kinds: dict[str, str] = {}
        self._order: list[str] = []
        self._next_index = 0
        self.last_gates: torch.Tensor | None = None
        if moe_cfg.router == "hippocampal":
            # Tap depths seen at this boundary: embeddings (-1) plus base blocks up to `depth`.
            self.router: _BaseRouter = HippocampalRouter(
                model_cfg, moe_cfg, list(range(-1, self.depth + 1))
            )
        else:
            self.router = MLPRouter(model_cfg, moe_cfg)
        if create_initial:
            for kind in moe_cfg.initial_kinds:
                self.add_expert(kind)

    @property
    def expert_order(self) -> list[str]:
        return list(self._order)

    def _allocate_id(self) -> str:
        while True:
            candidate = f"e{self._next_index}"
            self._next_index += 1
            if candidate not in self.experts:
                return candidate

    def add_expert(self, kind: str, expert_id: str | None = None, *, replay_head=False) -> str:
        if replay_head and not isinstance(self.router, HippocampalRouter):
            raise ValueError("incremental gates require the hippocampal router")
        if kind not in STRUCTURAL_MODULE_TYPES:
            raise ValueError(f"unknown expert kind {kind!r}")
        if expert_id is None:
            eid = self._allocate_id()
        else:
            eid = str(expert_id)
            if eid in self.experts:
                raise ValueError(f"expert id {eid!r} already exists")
            if not (eid.startswith("e") and eid[1:].isdigit()):
                raise ValueError(f"expert id must look like 'e<number>', got {eid!r}")
            self._next_index = max(self._next_index, int(eid[1:]) + 1)
        module = make_expert(kind, self.model_config, self.moe_config)
        module.to(self.router.context_mixer.q.weight)
        module.train(self.training)
        self.experts[eid] = module
        self.expert_kinds[eid] = kind
        self._order.append(eid)
        self.router.add_expert(eid, replay_head=replay_head)
        return eid

    def remove_expert(self, expert_id: str) -> nn.Module:
        if expert_id not in self.experts:
            raise KeyError(f"no such expert {expert_id!r}")
        module = self.experts[expert_id]
        del self.experts[expert_id]
        self.expert_kinds.pop(expert_id, None)
        self._order.remove(expert_id)
        self.router.remove_expert(expert_id)
        return module

    def expert_params(self, expert_id: str | None = None):
        if expert_id is None:
            return self.experts.parameters()
        return self.experts[expert_id].parameters()

    def router_parameters(self):
        return self.router.parameters()

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        taps: dict[int, torch.Tensor],
        force_expert: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        order = list(self._order)
        if not order:
            raise RuntimeError(f"MoE layer {self.layer_id!r} has no experts")
        logits = self.router.route(h, taps, order)
        if force_expert is not None:
            if force_expert not in self.experts:
                raise KeyError(f"cannot force unknown expert {force_expert!r}")
            gates = torch.zeros_like(logits)
            gates[..., order.index(force_expert)] = 1.0
        else:
            gates = torch.sigmoid(logits)
        out = h
        for index, eid in enumerate(order):
            expert = self.experts[eid]
            if module_uses_rope(expert):
                transformed = expert(h, cos, sin)
            else:
                transformed = expert(h)
            delta = transformed - h
            out = out + gates[..., index].unsqueeze(-1) * delta
        self.last_gates = gates.detach()
        if self.router.replay_heads:
            # Replay heads learn binary membership, never a uniform traffic quota.
            keep = [i for i, eid in enumerate(order) if eid not in self.router.replay_heads]
            if not keep:
                return out, gates, gates.new_zeros(())
            balanced = gates[..., keep]
        else:
            balanced = gates
        n_experts = balanced.size(-1)
        # Auxiliary router regularizers (used only while training a router; they do
        # not change the model's forward output or expert-insertion identity):
        #  - gate-mass penalty: each token's independent gates should allocate total
        #    mass ~1 (one-hot-like routing) instead of all-zero or all-one collapse;
        #  - load-balance penalty: across the batch, the average gate per expert should
        #    be uniform (Switch-style), so router training does not collapse every
        #    token onto a single expert in a local minimum.
        gate_mass = balanced.sum(dim=-1)
        mass_penalty = (gate_mass - 1.0).pow(2).mean()
        mean_gates = balanced.mean(dim=(0, 1))
        balance_penalty = n_experts * mean_gates.pow(2).sum() - 1.0
        aux = mass_penalty + balance_penalty.clamp_min(0.0)
        return out, gates, aux


class MoELM(nn.Module):
    """Expandable MoE language model: TransformerLM cortex + gated expert layers."""

    def __init__(
        self, model_cfg: ModelConfig, moe_cfg: MoEConfig, *, create_initial: bool = True
    ) -> None:
        super().__init__()
        if not moe_cfg.enabled:
            raise ValueError("MoELM requires moe.enabled=true")
        self.model_config = model_cfg
        self.moe_config = moe_cfg
        self.cortex = TransformerLM(model_cfg)
        self.moe = nn.ModuleDict()
        for depth in sorted(moe_cfg.depths):
            lid = f"d{depth}"
            self.moe[lid] = MoELayer(
                lid, depth, model_cfg, moe_cfg, create_initial=create_initial
            )
        self._routing_override: dict[str, str] | None = None
        self.last_aux_loss = torch.zeros(())
        self.last_routing: dict[str, dict] = {}

    # -- architecture bookkeeping ------------------------------------------
    def architecture(self) -> dict:
        return {
            "layers": {
                lid: {
                    "depth": int(layer.depth),
                    "experts": [
                        {"id": eid, "kind": layer.expert_kinds[eid],
                         **({"replay_head": True} if eid in layer.router.replay_heads else {})}
                        for eid in layer.expert_order
                    ],
                }
                for lid, layer in self.moe.items()
            }
        }

    @classmethod
    def from_architecture(
        cls, model_cfg: ModelConfig, moe_cfg: MoEConfig, arch: dict
    ) -> "MoELM":
        if not isinstance(arch, dict) or "layers" not in arch:
            raise ValueError("MoE architecture must contain 'layers'")
        model = cls(model_cfg, moe_cfg, create_initial=False)
        layers = arch["layers"]
        if not isinstance(layers, dict):
            raise ValueError("MoE architecture 'layers' must be a mapping")
        if set(layers) != set(model.moe.keys()):
            raise ValueError(
                f"architecture layers {sorted(layers)} do not match configured depths "
                f"{sorted(model.moe.keys())}"
            )
        for lid in model.moe.keys():
            # IDs are local to a layer: d-1.e0 and d1.e0 are different experts.
            seen_expert_ids: set[str] = set()
            spec = layers[lid]
            if not isinstance(spec, dict) or "experts" not in spec:
                raise ValueError(f"architecture layer {lid!r} must contain 'experts'")
            if "depth" in spec and int(spec["depth"]) != model.moe[lid].depth:
                raise ValueError(f"architecture layer {lid!r} depth mismatch")
            experts = spec["experts"]
            if not isinstance(experts, list) or not experts:
                raise ValueError(f"architecture layer {lid!r} needs at least one expert")
            for item in experts:
                if not isinstance(item, dict) or "id" not in item or "kind" not in item:
                    raise ValueError("each expert entry needs 'id' and 'kind'")
                eid = str(item["id"])
                if eid in seen_expert_ids:
                    raise ValueError(f"duplicate expert id {eid!r} in architecture")
                seen_expert_ids.add(eid)
                model.moe[lid].add_expert(str(item["kind"]), expert_id=eid,
                                          replay_head=item.get("replay_head", False))
        return model

    # -- expert edits -------------------------------------------------------
    def add_expert(self, layer_id: str, kind: str, expert_id: str | None = None,
                   *, replay_head: bool = False) -> str:
        if layer_id not in self.moe:
            raise KeyError(f"unknown MoE layer {layer_id!r}; have {sorted(self.moe.keys())}")
        if kind not in self.moe_config.allowed_kinds:
            raise ValueError(
                f"expert kind {kind!r} not in allowed_kinds {self.moe_config.allowed_kinds}"
            )
        return self.moe[layer_id].add_expert(kind, expert_id=expert_id, replay_head=replay_head)

    def remove_expert(self, layer_id: str, expert_id: str) -> nn.Module:
        if layer_id not in self.moe:
            raise KeyError(f"unknown MoE layer {layer_id!r}")
        return self.moe[layer_id].remove_expert(expert_id)

    def expert_stats(self) -> dict:
        layers: dict[str, dict] = {}
        total_expert_params = 0
        total_router_params = 0
        for lid, layer in self.moe.items():
            experts = {
                eid: {"kind": layer.expert_kinds[eid], "params": count_expert_params(mod)}
                for eid, mod in layer.experts.items()
            }
            e_params = sum(v["params"] for v in experts.values())
            r_params = int(sum(p.numel() for p in layer.router.parameters()))
            total_expert_params += e_params
            total_router_params += r_params
            layers[lid] = {
                "depth": int(layer.depth),
                "experts": experts,
                "expert_params": e_params,
                "router_params": r_params,
            }
        cortex_params = int(sum(p.numel() for p in self.cortex.parameters()))
        return {
            "layers": layers,
            "expert_params": total_expert_params,
            "router_params": total_router_params,
            "cortex_params": cortex_params,
            "total_params": int(sum(p.numel() for p in self.parameters())),
        }

    def parameter_report(self) -> dict:
        stats = self.expert_stats()
        return {
            "total": stats["total_params"],
            "cortex": stats["cortex_params"],
            "experts": stats["expert_params"],
            "routers": stats["router_params"],
        }

    # -- routing overrides (for forced-expert evaluation) --------------------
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

    def clear_routing_override(self) -> None:
        self._routing_override = None

    # -- cortex protection ---------------------------------------------------
    def cortex_parameters(self):
        return self.cortex.parameters()

    def load_cortex_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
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

    # -- forward -------------------------------------------------------------
    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        force_experts: dict[str, str] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        cortex = self.cortex
        if idx.size(1) > self.model_config.max_seq_len:
            raise ValueError(
                f"sequence length {idx.size(1)} exceeds max_seq_len {self.model_config.max_seq_len}"
            )
        x = cortex.tok_emb(idx)
        taps: dict[int, torch.Tensor] = {-1: x}
        aux_total: torch.Tensor | None = None
        self.last_routing = {}
        override_map = force_experts if force_experts is not None else self._routing_override
        if override_map is not None:
            for lid, eid in override_map.items():
                if lid not in self.moe:
                    raise KeyError(f"unknown MoE layer {lid!r}")
                if eid not in self.moe[lid].experts:
                    raise KeyError(f"unknown expert {eid!r} in layer {lid!r}")
        if "d-1" in self.moe:
            layer = self.moe["d-1"]
            forced = override_map.get("d-1") if override_map else None
            x, _, aux = layer(x, cortex.rope_cos, cortex.rope_sin, taps, force_expert=forced)
            taps[-1] = x
            aux_total = aux
            self.last_routing["d-1"] = {
                "gates": layer.last_gates,
                "expert_order": list(layer.expert_order),
            }
        for depth, block in enumerate(cortex.blocks):
            x = block(x, cortex.rope_cos, cortex.rope_sin)
            taps[depth] = x
            lid = f"d{depth}"
            if lid in self.moe:
                layer = self.moe[lid]
                forced = override_map.get(lid) if override_map else None
                x, _, aux = layer(x, cortex.rope_cos, cortex.rope_sin, taps, force_expert=forced)
                taps[depth] = x
                aux_total = aux if aux_total is None else aux_total + aux
                self.last_routing[lid] = {
                    "gates": layer.last_gates,
                    "expert_order": list(layer.expert_order),
                }
        self.last_aux_loss = (
            aux_total
            if aux_total is not None
            else torch.zeros((), device=x.device, dtype=x.dtype)
        )
        x = cortex.norm(x)
        logits = cortex.lm_head(x)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

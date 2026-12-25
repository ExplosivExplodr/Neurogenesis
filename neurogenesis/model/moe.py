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
New adapters also use their gate for a zero-initialized causal logit readout.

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
from .idea_context_limit import CONTEXT_GAIN, CONTEXT_LIMIT, ContextLimitAdapter
from .idea_monotone_read import MonotoneSelfAttention
from .idea_prefix_logits import PrefixLogitAdapter
from .idea_transition import TransitionRead
from .memory import MemoryLayer
from .structural import ExpandableBlock, ResidualAdapter, module_uses_rope
from .transformer import TransformerLM


def make_expert(
    kind: str, model_cfg: ModelConfig, moe_cfg: MoEConfig, *,
    successor_read: bool = True, source_read: bool = True, prefix_logits: bool = True,
    monotone_read: bool = True, context_limit: float | None = CONTEXT_LIMIT,
    context_gain: float = CONTEXT_GAIN,
) -> nn.Module:
    """Create one identity-preserving residual expert."""
    if kind not in STRUCTURAL_MODULE_TYPES:
        raise ValueError(f"unknown expert kind {kind!r}; allowed: {STRUCTURAL_MODULE_TYPES}")
    if kind == "transformer_layer":
        return ExpandableBlock(
            model_cfg, successor_read=successor_read, source_read=source_read,
            monotone_read=monotone_read,
        )
    if kind == "adapter":
        if prefix_logits:
            if context_limit is not None:
                return ContextLimitAdapter(
                    model_cfg.d_model, moe_cfg.adapter_hidden, model_cfg.vocab_size,
                    context_limit=context_limit, context_gain=context_gain,
                )
            return PrefixLogitAdapter(model_cfg.d_model, moe_cfg.adapter_hidden, model_cfg.vocab_size)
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
        attn_out = F.scaled_dot_product_attention(
            q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), is_causal=True
        ).squeeze(1)
        positions = torch.arange(1, t + 1, device=x.device, dtype=x.dtype).view(1, t, 1)
        prefix_mean = x.cumsum(dim=1) / positions
        prev = F.pad(x[:, :-1], (0, 0, 1, 0)) if t > 1 else torch.zeros_like(x)
        return (
            x
            + self.proj(attn_out)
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

    def _project_and_replay(
        self, h: torch.Tensor, taps: dict[int, torch.Tensor], *, need_query: bool, need_replay: bool
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        query = self.context_mixer(self._project(h, taps)) if need_query else None
        prefix = self.replay_features(taps) if need_replay else None
        return query, prefix

    def route(
        self, h: torch.Tensor, taps: dict[int, torch.Tensor], expert_order: list[str]
    ) -> torch.Tensor:
        if not expert_order:
            raise ValueError("cannot route with zero experts")
        has_replay = bool(self.replay_heads)
        need_query = (not has_replay) or any(eid not in self.replay_heads for eid in expert_order)
        query, prefix = self._project_and_replay(
            h, taps, need_query=need_query, need_replay=has_replay
        )
        # Compute each expert's logit independently so that adding or removing an
        # expert cannot perturb another expert's gate through matmul reduction order.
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
        self.last_query = (query if query is not None else prefix).detach()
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

    def _fuse(self, taps: dict[int, torch.Tensor]) -> torch.Tensor:
        selected: dict[int, torch.Tensor] = {}
        for depth in self.tap_depths:
            if depth not in taps:
                raise KeyError(f"tap depth {depth} missing from cortex taps")
            selected[depth] = taps[depth]
        fused, relationship = self.hippocampus.fuse_taps(selected)
        self.last_relationship_weights = relationship.detach()
        return fused

    def _project_from_fused(self, fused: torch.Tensor) -> torch.Tensor:
        query = self.hippocampus.query_net(fused)
        read, _ = self.hippocampus.retrieve(query)
        # Preserve tap information and gradients even when retrieval collapses to one slot.
        return fused + read

    def _replay_from_fused(self, fused: torch.Tensor) -> torch.Tensor:
        normed = F.layer_norm(fused, (self.d_h,))
        cumulative = normed.cumsum(dim=1)
        if self.tap_depths == [-1]:
            return cumulative
        positions = torch.arange(
            1, cumulative.size(1) + 1, device=cumulative.device, dtype=cumulative.dtype
        ).view(1, -1, 1)
        return cumulative / positions

    def _project(self, h: torch.Tensor, taps: dict[int, torch.Tensor]) -> torch.Tensor:
        return self._project_from_fused(self._fuse(taps))

    def _project_and_replay(
        self, h: torch.Tensor, taps: dict[int, torch.Tensor], *, need_query: bool, need_replay: bool
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        # Fuse taps once and share across both query and replay paths.
        fused = self._fuse(taps)
        query = self.context_mixer(self._project_from_fused(fused)) if need_query else None
        prefix = self._replay_from_fused(fused) if need_replay else None
        return query, prefix

    def replay_features(self, taps: dict[int, torch.Tensor]) -> torch.Tensor:
        # A causal linear readout of the frozen hippocampal tap representation.
        # No task IDs, token offsets or future tokens enter this computation.
        selected = {depth: taps[depth] for depth in self.tap_depths}
        fused, _ = self.hippocampus.fuse_taps(selected)
        return self._replay_from_fused(fused)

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

    def add_expert(
        self, kind: str, expert_id: str | None = None, *,
        replay_head: bool = False, successor_read: bool = True, source_read: bool = True,
        prefix_logits: bool = True, monotone_read: bool = True,
        context_limit: float | None = CONTEXT_LIMIT, context_gain: float = CONTEXT_GAIN,
    ) -> str:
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
        module = make_expert(
            kind, self.model_config, self.moe_config,
            successor_read=successor_read, source_read=source_read, prefix_logits=prefix_logits,
            monotone_read=monotone_read, context_limit=context_limit, context_gain=context_gain,
        )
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
        force_gate_mask: torch.Tensor | None = None,
        logit_deltas: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        order = list(self._order)
        if not order:
            raise RuntimeError(f"MoE layer {self.layer_id!r} has no experts")
        logits = self.router.route(h, taps, order)
        if force_expert is not None:
            if force_expert not in self.experts:
                raise KeyError(f"cannot force unknown expert {force_expert!r}")
            gates = torch.zeros_like(logits)
            if force_gate_mask is not None:
                if tuple(force_gate_mask.shape) != tuple(logits.shape[:2]):
                    raise ValueError(
                        f"expected force_gate_mask shape {tuple(logits.shape[:2])}, "
                        f"got {tuple(force_gate_mask.shape)}"
                    )
                gates[..., order.index(force_expert)] = force_gate_mask.to(
                    device=gates.device, dtype=gates.dtype
                )
            else:
                gates[..., order.index(force_expert)] = 1.0
        else:
            gates = torch.sigmoid(logits)
        out = h
        for index, eid in enumerate(order):
            if force_expert is not None and eid != force_expert:
                continue
            expert = self.experts[eid]
            if module_uses_rope(expert):
                transformed = expert(h, cos, sin)
            else:
                transformed = expert(h)
            delta = transformed - h
            gate = gates[..., index].unsqueeze(-1)
            out = out + gate * delta
            if logit_deltas is not None and isinstance(expert, PrefixLogitAdapter):
                logit_delta = expert.logit_delta(h)
                logit_deltas.append(gate.to(logit_delta.dtype) * logit_delta)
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


def serialize_moe_expert(layer: MoELayer, eid: str) -> dict:
    """Serialize one MoE expert's structural metadata for checkpoint round-trip."""
    spec: dict = {"id": eid, "kind": layer.expert_kinds[eid]}
    if eid in layer.router.replay_heads:
        spec["replay_head"] = True
    expert = layer.experts[eid]
    if isinstance(expert, PrefixLogitAdapter):
        spec["prefix_logits"] = True
        if isinstance(expert, ContextLimitAdapter):
            spec["context_limit"] = expert.context_limit
            spec["context_gain"] = expert.context_gain
    if isinstance(expert, ExpandableBlock):
        if isinstance(expert.attn, MonotoneSelfAttention):
            spec["monotone_read"] = True
        if expert.successor is not None:
            spec["successor_read"] = True
            if isinstance(expert.successor, TransitionRead):
                spec["source_read"] = True
    return spec


def restore_moe_expert(layer: MoELayer, item: dict) -> str:
    """Validate and restore one MoE expert from its serialized architecture entry."""
    if not isinstance(item, dict) or "id" not in item or "kind" not in item:
        raise ValueError("each expert entry needs 'id' and 'kind'")
    eid = str(item["id"])
    kind = str(item["kind"])
    # Rebuild plain and successor-only experts without adding new gains.
    successor_read = item.get("successor_read", False)
    if not isinstance(successor_read, bool) or (
        successor_read and kind != "transformer_layer"
    ):
        raise ValueError("invalid successor_read for expert")
    source_read = item.get("source_read", False)
    if not isinstance(source_read, bool) or (source_read and not successor_read):
        raise ValueError("invalid source_read for expert")
    prefix_logits = item.get("prefix_logits", False)
    if not isinstance(prefix_logits, bool) or (prefix_logits and kind != "adapter"):
        raise ValueError("invalid prefix_logits for expert")
    context_limit = item.get("context_limit", None)
    if context_limit is not None and not prefix_logits:
        raise ValueError("invalid context_limit for expert")
    context_gain = item.get("context_gain", 1.0)
    if "context_gain" in item and context_limit is None:
        raise ValueError("invalid context_gain for expert")
    monotone_read = item.get("monotone_read", False)
    if not isinstance(monotone_read, bool) or (
        monotone_read and kind != "transformer_layer"
    ):
        raise ValueError("invalid monotone_read for expert")
    return layer.add_expert(
        kind,
        expert_id=eid,
        replay_head=item.get("replay_head", False),
        successor_read=successor_read,
        source_read=source_read,
        prefix_logits=prefix_logits,
        monotone_read=monotone_read,
        context_limit=context_limit,
        context_gain=context_gain,
    )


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
        self._forced_gate_mask: torch.Tensor | None = None
        self.last_aux_loss = torch.zeros(())
        self.last_routing: dict[str, dict] = {}

    # -- architecture bookkeeping ------------------------------------------
    def architecture(self) -> dict:
        return {
            "layers": {
                lid: {
                    "depth": int(layer.depth),
                    "experts": [serialize_moe_expert(layer, eid) for eid in layer.expert_order],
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
                restore_moe_expert(model.moe[lid], item)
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

    def set_forced_gate_mask(self, mask: torch.Tensor | None) -> None:
        if mask is not None and mask.dim() != 2:
            raise ValueError("forced gate mask must have shape (B, T)")
        self._forced_gate_mask = mask

    def clear_routing_override(self) -> None:
        self._routing_override = None
        self._forced_gate_mask = None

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
        logit_deltas: list[torch.Tensor] = []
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
            x, _, aux = layer(
                x, cortex.rope_cos, cortex.rope_sin, taps, force_expert=forced,
                force_gate_mask=self._forced_gate_mask if forced is not None else None,
                logit_deltas=logit_deltas,
            )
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
                x, _, aux = layer(
                    x, cortex.rope_cos, cortex.rope_sin, taps, force_expert=forced,
                    force_gate_mask=self._forced_gate_mask if forced is not None else None,
                    logit_deltas=logit_deltas,
                )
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
        for delta in logit_deltas:
            logits = logits + delta.to(logits.dtype)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

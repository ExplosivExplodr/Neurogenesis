"""Dynamic Mixture-of-Experts: routing, specialization and controlled creation (Phase 5).

Phase 5 builds on the Phase 4 structural-growth discipline:

- **Specialised experts** — every expert is an identity-preserving residual
  module (`adapter`, `memory_layer` or `transformer_layer`); one expert can be
  trained alone on a chosen task/domain while the cortex, router and other
  experts stay frozen.
- **Hippocampal expert routing** — `HippocampalRouter` routes tokens using the
  Phase 2 `Hippocampus` tap fusion over cortical depths and learned associative
  expert keys; `train_router` trains only router parameters on a task mixture.
- **Dynamic expert creation** — `MoEManager` uses the Phase 4 hippocampal
  proposer (cortical tap demand + outcome factors) to rank candidate
  `(expert_kind, depth)` creations, inserts the new expert identity-preservingly
  (probe logits bitwise unchanged), trains only the new expert, accepts only if
  the validation metric improves by at least `moe.min_relative_improvement`
  (saving a `moe` checkpoint), and otherwise removes it and verifies bitwise
  rollback of the whole model.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .checkpoint import load_checkpoint, save_checkpoint, state_dict_digest
from .config import Config, StructuralConfig
from .data.lm import load_prepared, sample_lm_batch
from .data.multidomain import DOMAIN_INDEX, sample_multidomain_batch, multidomain_train_batch
from .data.synthetic import synthetic_train_batch
from .eval import evaluate_language_model, evaluate_multidomain, evaluate_synthetic
from .model.moe import MoELM, count_expert_params, make_expert
from .proposer import HippocampalProposer, Proposal
from .seeding import set_seed
from .train import lr_lambda

PROBE_STEP = 9_500_000


# ---------------------------------------------------------------------------
# Task evaluation, batches and losses
# ---------------------------------------------------------------------------
def _resolve_data(cfg: Config, data=None, root=None):
    if cfg.data.source == "tinystories" and data is None:
        data = load_prepared(cfg, root, verify=False)
    return data


def evaluate_model(model: torch.nn.Module, cfg: Config, data=None, device=None) -> dict:
    """Evaluate `model` on the configured Phase 5 task (lower/higher direction)."""
    device = torch.device(device or "cpu")
    model.eval()
    mc = cfg.moe
    if cfg.data.source == "tinystories":
        if data is None:
            raise ValueError("data is required for tinystories evaluation")
        raw = evaluate_language_model(
            model,
            data.valid_tokens,
            data.valid_token_bytes,
            seq_len=mc.seq_len,
            batch_size=mc.batch_size,
            n_windows=mc.eval_windows,
            device=device,
        )
        score = float(raw["bpb"])
        direction = "lower"
    elif cfg.data.source == "synthetic":
        raw = evaluate_synthetic(
            model,
            cfg.data,
            n_samples=cfg.data.synthetic_eval_samples,
            batch_size=max(mc.batch_size, 256),
            device=device,
        )
        score = float(raw["accuracy"])
        direction = "higher"
    elif cfg.data.source == "multidomain":
        raw = evaluate_multidomain(
            model,
            cfg.data,
            n_samples=cfg.data.multidomain_eval_samples,
            batch_size=max(mc.batch_size, 256),
            device=device,
        )
        score = float(raw["accuracy"])
        direction = "higher"
    else:
        raise ValueError(
            f"unsupported data.source for MoE evaluation: {cfg.data.source!r} "
            "(use tinystories, synthetic or multidomain)"
        )
    return {"score": score, "direction": direction, "raw": raw}


def relative_improvement(before: float, after: float, direction: str) -> float:
    if direction == "lower":
        return (before - after) / max(abs(before), 1e-12)
    if direction == "higher":
        return (after - before) / max(abs(before), 1e-12)
    raise ValueError(f"unknown direction: {direction!r}")


def task_batch(cfg: Config, data, step: int, *, domains: list[str] | None = None):
    mc = cfg.moe
    if cfg.data.source == "tinystories":
        if data is None:
            raise ValueError("data is required for tinystories batches")
        return sample_lm_batch(data.train_tokens, mc.batch_size, mc.seq_len, mc.seed, step)
    if cfg.data.source == "synthetic":
        return synthetic_train_batch(cfg.data, mc.batch_size, mc.seed, step)
    if cfg.data.source == "multidomain":
        x, y, _ = multidomain_train_batch(
            cfg.data, mc.batch_size, mc.seed, step, domains=domains
        )
        return x, y
    raise ValueError(
        "built-in Phase 5 training supports data.source 'tinystories', 'synthetic' or 'multidomain'"
    )


def task_loss(model: torch.nn.Module, cfg: Config, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if cfg.data.source == "tinystories":
        _, loss = model(x, y)
        return loss
    logits = model(x)
    if isinstance(logits, tuple):
        logits = logits[0]
    return F.cross_entropy(logits[:, -1, :].float(), y)


def _loss_with_balance(
    model: torch.nn.Module, cfg: Config, x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    base = task_loss(model, cfg, x, y)
    aux = getattr(model, "last_aux_loss", torch.zeros((), device=x.device))
    weight = float(cfg.moe.balance_weight)
    total = base + weight * aux if weight > 0 else base
    return total, aux


# ---------------------------------------------------------------------------
# Expert-only and router-only training
# ---------------------------------------------------------------------------
def train_expert(
    model: MoELM,
    layer_id: str,
    expert_id: str,
    cfg: Config,
    data=None,
    device="cpu",
    seed_offset: int = 0,
    domains: list[str] | None = None,
    force_gate: bool = True,
    early_stop_seed: int | None = None,
) -> dict:
    """Train only one expert on the configured task; everything else stays frozen.

    With `force_gate=True` only this expert is active in its layer, starting
    at a deterministic per-sequence onset that can include the first token.
    With `force_gate=False` (dynamic creation) the current router
    gates are kept, so the expert learns to contribute through its actual
    routing gate in the existing mixture.
    """
    device = torch.device(device)
    mc = cfg.moe
    model.to(device)
    if layer_id not in model.moe:
        raise KeyError(f"unknown MoE layer {layer_id!r}")
    if expert_id not in model.moe[layer_id].experts:
        raise KeyError(f"unknown expert {expert_id!r} in layer {layer_id!r}")
    for p in model.parameters():
        p.requires_grad_(False)
    params: list[torch.nn.Parameter] = []
    for p in model.moe[layer_id].experts[expert_id].parameters():
        p.requires_grad_(True)
        params.append(p)
    if not params:
        raise RuntimeError("expert has no trainable parameters")
    stopping = early_stop_seed is not None
    if stopping and (cfg.data.source != "multidomain" or len(domains or []) != 1):
        raise ValueError("early stopping requires a single target domain")
    budget = 300 if stopping else int(mc.train_steps)
    checks, streak = [], 0
    opt = torch.optim.AdamW(params, lr=mc.lr, betas=(0.9, 0.95), weight_decay=mc.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_lambda(s, mc.warmup_steps, budget, mc.min_lr_ratio)
    )
    previous_mask = getattr(model, "_forced_gate_mask", None)
    previous_override = None
    if getattr(model, "_routing_override", None) is not None:
        previous_override = dict(model._routing_override)
    if force_gate:
        model.set_routing_override({layer_id: expert_id})
    else:
        model.set_routing_override(None)
    losses: list[float] = []
    try:
        model.set_forced_gate_mask(None)
        model.train()
        for step in range(budget):
            x, y = task_batch(cfg, data, int(seed_offset) + step, domains=domains)
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            if force_gate and x.size(1) > 1:
                b, t = x.shape
                gen = torch.Generator().manual_seed(
                    (int(mc.seed) * 1_000_003 + (int(seed_offset) + step) * 131 + 17)
                    % (2**63 - 1)
                )
                onset = torch.randint(0, t, (b, 1), generator=gen, device="cpu")
                full = torch.rand((b, 1), generator=gen, device="cpu") < 0.5
                onset = torch.where(full, torch.zeros_like(onset), onset)
                mask = (torch.arange(t, device="cpu").unsqueeze(0) >= onset).to(
                    device=device, dtype=torch.float32
                )
                model.set_forced_gate_mask(mask)
            try:
                loss = task_loss(model, cfg, x, y)
            finally:
                model.set_forced_gate_mask(None)
            losses.append(float(loss.detach().item()))
            loss.backward()
            if mc.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, mc.grad_clip)
            opt.step()
            sched.step()
            if stopping and (step + 1) % 10 == 0:
                scores = evaluate_multidomain(
                    model, cfg.data, n_samples=512, batch_size=128, device=device,
                    seed=early_stop_seed + len(checks), domains=domains,
                )
                accuracy = scores["per_domain"][domains[0]]["accuracy"]
                checks.append(accuracy)
                model.train()
                streak = streak + 1 if accuracy >= 0.99 else 0
                if streak == 3:
                    break
    finally:
        model.set_routing_override(previous_override)
        model.set_forced_gate_mask(previous_mask)
        model.eval()
    return {
        "steps": len(losses),
        **({"checks": checks, "converged": streak == 3} if stopping else {}),
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "trainable_params": int(sum(p.numel() for p in params)),
        "layer_id": layer_id,
        "expert_id": expert_id,
        "domains": list(domains) if domains else None,
    }


def _fit_replay_head(model, cfg, domains, seed_offset, device, head):
    """Fit one binary key and bias on existing multidomain replay, without a task oracle."""
    lid, eid, target = head
    router = model.moe[lid].router
    if lid != "d-1" or eid not in router.replay_heads or cfg.data.source != "multidomain":
        raise ValueError("expected an embedding-level multidomain replay head")
    if target not in (domains or []) or len(set(domains)) < 2:
        raise ValueError("target and old replay domains required")
    model.eval()
    mc = cfg.moe
    key, bias = router.expert_keys[eid], router.expert_bias[eid]
    key.requires_grad_(True)
    bias.requires_grad_(True)
    with torch.no_grad():
        batches = [multidomain_train_batch(cfg.data, mc.batch_size, mc.seed, seed_offset + i,
                                            domains=domains) for i in range(mc.router_steps)]
        x, _, ids = (torch.cat(parts).to(device) for parts in zip(*batches))
        positive = ids == DOMAIN_INDEX[target]
        if not positive.any() or positive.all():
            raise ValueError("replay must include both positive and negative examples")
        tap = model.cortex.tok_emb(x)
        if _is_unified_model(model):
            slot = model._fast_slot.get(-1)
            if slot is not None:
                tap = model.fast[slot](tap)
            for mid in model._extras_by_depth().get(-1, []):
                tap = model._forward_extra(
                    model.extra[mid], tap, model.cortex.rope_cos, model.cortex.rope_sin
                )
        features = router.replay_features({-1: tap}) * router.scale
        # Only the answer position needs a positive gate. Protect all old prefixes.
        pos = features[positive, -1]
        neg = features[~positive].flatten(0, 1)

    opt = torch.optim.LBFGS([key, bias], max_iter=mc.router_steps, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(set_to_none=True)
        loss = (F.softplus(-(pos @ key + bias)).mean() + F.softplus(neg @ key + bias).mean()) / 2
        loss.backward()
        return loss

    first = opt.step(closure)
    return dict(steps=opt.state[key]["n_iter"], loss_first=first.item(), loss_last=closure().item(),
                trainable_params=key.numel() + 1)


def train_router(
    model: MoELM,
    cfg: Config,
    data=None,
    device="cpu",
    seed_offset: int = 0,
    domains: list[str] | None = None,
    replay_head: tuple[str, str, str] | None = None,
) -> dict:
    """Train only the router parameters on the configured task; experts/cortex frozen."""
    device = torch.device(device)
    mc = cfg.moe
    model.to(device)
    model.set_routing_override(None)
    for p in model.parameters():
        p.requires_grad_(False)
    if replay_head is not None:
        return _fit_replay_head(model, cfg, domains, seed_offset, device, replay_head)
    params: list[torch.nn.Parameter] = []
    for layer in model.moe.values():
        for p in layer.router_parameters():
            p.requires_grad_(True)
            params.append(p)
    if not params:
        raise RuntimeError("model has no router parameters")
    opt = torch.optim.AdamW(params, lr=mc.router_lr, betas=(0.9, 0.95), weight_decay=mc.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_lambda(s, mc.router_warmup_steps, mc.router_steps, mc.min_lr_ratio)
    )
    model.train()
    losses: list[float] = []
    for step in range(int(mc.router_steps)):
        x, y = task_batch(cfg, data, int(seed_offset) + step, domains=domains)
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        loss, _ = _loss_with_balance(model, cfg, x, y)
        losses.append(float(loss.detach().item()))
        loss.backward()
        if mc.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, mc.grad_clip)
        opt.step()
        sched.step()
    model.eval()
    return {
        "steps": int(mc.router_steps),
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "trainable_params": int(sum(p.numel() for p in params)),
    }


# ---------------------------------------------------------------------------
# Specialization / cooperation diagnostics
# ---------------------------------------------------------------------------
@torch.no_grad()
def expert_domain_matrix(
    model: MoELM, cfg: Config, *, data=None, device="cpu"
) -> dict:
    """Evaluate every layer/expert forced alone (gate 1) on the configured task."""
    device = torch.device(device)
    out: dict[str, dict] = {}
    for lid, layer in model.moe.items():
        per_expert: dict[str, dict] = {}
        for eid in layer.expert_order:
            model.set_routing_override({lid: eid})
            val = evaluate_model(model, cfg, data, device)
            per_expert[eid] = {
                "kind": layer.expert_kinds[eid],
                "score": val["score"],
                "direction": val["direction"],
                "raw": val["raw"],
            }
        model.set_routing_override(None)
        out[lid] = per_expert
    return out


@torch.no_grad()
def routing_stats(
    model: MoELM,
    cfg: Config,
    *,
    device="cpu",
    batch_size: int | None = None,
    n_batches: int = 8,
    seed: int = 24601,
) -> dict:
    """Per-domain routing distributions (gates at the answer position)."""
    if cfg.data.source != "multidomain":
        raise ValueError("routing_stats currently supports data.source='multidomain'")
    device = torch.device(device)
    model.eval()
    model.set_routing_override(None)
    bs = int(batch_size or max(cfg.moe.batch_size, 64))
    out: dict[str, dict] = {}
    for lid, layer in model.moe.items():
        order = layer.expert_order
        kinds = {eid: layer.expert_kinds[eid] for eid in order}
        per_domain: dict[str, dict] = {}
        relation_sum: torch.Tensor | None = None
        relation_count = 0
        for domain_index, domain in enumerate(cfg.data.multidomain_domains):
            gen = torch.Generator()
            gen.manual_seed((int(seed) * 1009 + domain_index * 7919 + 23) % (2**63 - 1))
            gate_sums = torch.zeros(len(order))
            argmax_counts = torch.zeros(len(order))
            active_sum = 0.0
            coactive = 0
            total = 0
            for _ in range(int(n_batches)):
                x, _, _ = sample_multidomain_batch(cfg.data, bs, gen, domains=[domain])
                model(x.to(device))
                gates = model.last_routing[lid]["gates"][:, -1, :].float().cpu()
                gate_sums += gates.sum(dim=0)
                argmax_counts += gates.argmax(dim=-1).bincount(
                    minlength=len(order)
                ).float()
                active = (gates > 0.5).float()
                active_sum += float(active.sum().item())
                coactive += int((active.sum(dim=1) >= 2).sum().item())
                total += int(gates.size(0))
                router = layer.router
                rw = getattr(router, "last_relationship_weights", None)
                if rw is not None:
                    vec = rw.reshape(-1, rw.size(-1)).float().mean(dim=0).cpu()
                    relation_sum = vec if relation_sum is None else relation_sum + vec
                    relation_count += 1
            mean_gates = gate_sums / max(1, total)
            share = argmax_counts / max(1, total)
            per_domain[domain] = {
                "mean_gates": {eid: float(v) for eid, v in zip(order, mean_gates)},
                "argmax_share": {eid: float(v) for eid, v in zip(order, share)},
                "mean_active_experts": active_sum / max(1, total),
                "coactivation_rate": coactive / max(1, total),
                "samples": total,
            }
        result: dict = {
            "expert_order": order,
            "expert_kinds": kinds,
            "per_domain": per_domain,
        }
        router = layer.router
        if hasattr(router, "tap_depths"):
            result["tap_depths"] = list(router.tap_depths)
            if relation_sum is not None and relation_count > 0:
                mean_rel = relation_sum / relation_count
                result["relationship_mean"] = {
                    str(d): float(v) for d, v in zip(router.tap_depths, mean_rel)
                }
        out[lid] = result
    return out


# ---------------------------------------------------------------------------
# Controlled expert creation: feasibility, checkpoints, manager
# ---------------------------------------------------------------------------
def _structural_view(cfg: Config) -> StructuralConfig:
    """Adapt MoE config fields into the Phase 4 proposer's StructuralConfig interface."""
    mc = cfg.moe
    return StructuralConfig(
        enabled=True,
        allowed_types=list(mc.allowed_kinds),
        candidate_depths=list(mc.depths),
        adapter_hidden=mc.adapter_hidden,
        memory_n_slots=mc.memory_n_slots,
        memory_d_mem=mc.memory_d_mem,
        max_new_params=mc.max_new_params,
        max_extra_modules=max(mc.max_experts, len(mc.initial_kinds)),
        max_layer_increase=1,
        train_steps=mc.train_steps,
        batch_size=mc.batch_size,
        seq_len=mc.seq_len,
        lr=mc.lr,
        warmup_steps=mc.warmup_steps,
        min_lr_ratio=mc.min_lr_ratio,
        weight_decay=mc.weight_decay,
        grad_clip=mc.grad_clip,
        min_relative_improvement=mc.min_relative_improvement,
        eval_windows=mc.eval_windows,
        seed=mc.seed,
        max_rounds=mc.max_rounds,
        probe_batch_size=mc.probe_batch_size,
        probe_seq_len=mc.probe_seq_len,
        type_prior=dict(mc.kind_prior),
    )


def expert_feasibility(model: MoELM, cfg: Config, proposal: Proposal) -> str | None:
    """Return None if a proposal respects the MoE creation constraints, else the reason."""
    mc = cfg.moe
    if not mc.enabled:
        return "moe.enabled=false"
    if not (hasattr(model, "moe") and hasattr(model, "cortex")):
        return "model does not have MoE layers (expected MoELM or UnifiedLM)"
    if proposal.module_type not in mc.allowed_kinds:
        return f"expert kind {proposal.module_type!r} not in allowed_kinds {mc.allowed_kinds}"
    depth = int(proposal.after_base_depth)
    if depth not in mc.depths:
        return f"depth {depth} not in moe.depths {mc.depths}"
    lid = f"d{depth}"
    if lid not in model.moe:
        return f"no MoE layer {lid!r} in model"
    layer = model.moe[lid]
    if len(layer.experts) >= mc.max_experts:
        return f"max_experts reached ({mc.max_experts}) in layer {lid}"
    module = make_expert(proposal.module_type, cfg.model, mc)
    new_params = count_expert_params(module)
    if new_params > mc.max_new_params:
        return f"expert would add {new_params} params > max_new_params {mc.max_new_params}"
    return None


def save_moe_checkpoint(
    path: str | Path,
    model: MoELM,
    cfg: Config,
    *,
    step: int,
    metrics: dict | None = None,
    extra: dict | None = None,
    data_fingerprint: str | None = None,
) -> dict:
    payload_extra = {"architecture": model.architecture()}
    if extra:
        payload_extra.update(extra)
    return save_checkpoint(
        path,
        model=model,
        config=cfg,
        kind="moe",
        step=int(step),
        tokens_seen=0,
        trainable="new_experts",
        data_fingerprint=data_fingerprint,
        metrics=metrics,
        extra=payload_extra,
        include_rng=False,
    )


def load_moe_checkpoint(path: str | Path, cfg: Config | None = None) -> tuple[MoELM, dict]:
    """Load a `moe` checkpoint, rebuilding the expert architecture before loading weights."""
    payload = load_checkpoint(path)
    meta = payload["meta"]
    if meta.get("kind") != "moe":
        raise ValueError(f"checkpoint at {path} has kind {meta.get('kind')!r}, expected 'moe'")
    arch = (payload["train_state"].get("extra") or {}).get("architecture")
    if arch is None:
        raise ValueError("moe checkpoint is missing its architecture record")
    ckpt_cfg = Config.from_dict(meta["config"])
    if cfg is not None:
        if cfg.model != ckpt_cfg.model:
            raise ValueError("checkpoint model config differs from the supplied config")
        if cfg.moe != ckpt_cfg.moe:
            raise ValueError("checkpoint moe config differs from the supplied config")
    model = MoELM.from_architecture(ckpt_cfg.model, ckpt_cfg.moe, arch)
    model.load_state_dict(payload["state_dict"], strict=True)
    return model, meta


def _protected_digest(
    model: torch.nn.Module, skip_layer: str | None = None, skip_expert: str | None = None
) -> str:
    """Digest of every model tensor except the candidate expert (and its router key/bias).

    Works for both `MoELM` (cortex + experts + routers) and `UnifiedLM` (which
    additionally protects the global hippocampus, fast weights, memory layers
    and structural extras).
    """
    h = hashlib.sha256()
    skip_prefix = (
        f"moe.{skip_layer}.experts.{skip_expert}."
        if skip_layer is not None and skip_expert is not None
        else None
    )
    skip_router_keys = set()
    if skip_layer is not None and skip_expert is not None:
        skip_router_keys = {
            f"moe.{skip_layer}.router.expert_keys.{skip_expert}",
            f"moe.{skip_layer}.router.expert_bias.{skip_expert}",
        }
    for key, value in sorted(model.state_dict().items()):
        if skip_prefix is not None and key.startswith(skip_prefix):
            continue
        if key in skip_router_keys:
            continue
        h.update(key.encode("utf-8"))
        t = value.detach().to("cpu").contiguous()
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _is_unified_model(model: torch.nn.Module) -> bool:
    return hasattr(model, "full_config") and type(model).__name__ == "UnifiedLM"


@dataclass
class ExpertRecord:
    attempt: int
    round_index: int
    proposal: dict
    layer_id: str | None
    expert_id: str | None
    kind: str | None
    params_new: int | None
    identity_preserved: bool | None
    score_before: float | None
    score_after: float | None
    direction: str | None
    relative_improvement: float | None
    accepted: bool
    rolled_back: bool
    rolled_back_digest_equal: bool | None
    cortex_intact: bool | None
    frozen_intact: bool | None
    trained_steps: int
    train_loss_first: float | None
    train_loss_last: float | None
    reason: str
    elapsed_s: float
    architecture: dict
    checkpoint: str | None
    raw_before: dict | None = None
    raw_after: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class MoEManager:
    """Runs hippocampal proposal -> identity-preserving expert creation -> validation/rollback."""

    def __init__(
        self,
        model: MoELM,
        cfg: Config,
        *,
        data=None,
        root=None,
        device="cpu",
        log=print,
        evaluate_fn=None,
        train_fn=None,
    ) -> None:
        cfg = cfg.validate()
        if not cfg.moe.enabled:
            raise ValueError("MoEManager requires moe.enabled=true")
        if not (hasattr(model, "moe") and hasattr(model, "cortex")):
            raise TypeError("MoEManager requires a MoELM or a UnifiedLM with moe.enabled")
        self.cfg = cfg
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.clear_routing_override()
        self.log = log
        self.data = _resolve_data(cfg, data, root)
        self.evaluate_fn = evaluate_fn or (
            lambda m: evaluate_model(m, cfg, self.data, self.device)
        )
        self.train_fn = train_fn or (
            lambda m, lid, eid, seed_offset: train_expert(
                m,
                lid,
                eid,
                cfg,
                self.data,
                self.device,
                seed_offset=seed_offset,
                force_gate=False,
            )
        )
        self.proposer = HippocampalProposer(cfg.model, _structural_view(cfg))
        self.history: list[ExpertRecord] = []
        self._accepted_count = 0

    def current_architecture(self) -> dict:
        return self.model.architecture()

    def evaluate(self, model=None) -> dict:
        return self.evaluate_fn(model if model is not None else self.model)

    def _probe_batch(self) -> torch.Tensor:
        mc = self.cfg.moe
        seq_len = min(int(mc.probe_seq_len), int(self.cfg.model.max_seq_len))
        if self.cfg.data.source == "tinystories":
            x, _ = sample_lm_batch(
                self.data.train_tokens, mc.probe_batch_size, seq_len, mc.seed, PROBE_STEP
            )
        elif self.cfg.data.source == "synthetic":
            x, _ = synthetic_train_batch(self.cfg.data, mc.probe_batch_size, mc.seed, PROBE_STEP)
        elif self.cfg.data.source == "multidomain":
            x, _, _ = multidomain_train_batch(
                self.cfg.data, mc.probe_batch_size, mc.seed, PROBE_STEP
            )
        else:
            raise ValueError(
                "the built-in MoE proposer probe requires data.source 'tinystories', "
                "'synthetic' or 'multidomain'"
            )
        return x.to(self.device)

    def _identity_probe_batch(self) -> torch.Tensor:
        mc = self.cfg.moe
        seq_len = min(int(mc.seq_len), int(mc.probe_seq_len), int(self.cfg.model.max_seq_len))
        batch = min(max(1, int(mc.probe_batch_size)), 8)
        if self.cfg.data.source == "tinystories":
            x, _ = sample_lm_batch(
                self.data.train_tokens, batch, seq_len, mc.seed, PROBE_STEP + 1
            )
        elif self.cfg.data.source == "synthetic":
            x, _ = synthetic_train_batch(self.cfg.data, batch, mc.seed, PROBE_STEP + 1)
        elif self.cfg.data.source == "multidomain":
            x, _, _ = multidomain_train_batch(self.cfg.data, batch, mc.seed, PROBE_STEP + 1)
        else:
            raise ValueError(
                "the built-in MoE identity probe requires data.source 'tinystories', "
                "'synthetic' or 'multidomain'"
            )
        return x.to(self.device)

    def rank_proposals(
        self, rejected: set[tuple[str, int]] | None = None, *, feasible_only: bool = True
    ) -> list[Proposal]:
        proposals = self.proposer.propose(self.model, self._probe_batch(), rejected=rejected)
        if feasible_only:
            proposals = [p for p in proposals if expert_feasibility(self.model, self.cfg, p) is None]
        return proposals

    def validate_proposal(
        self,
        proposal: Proposal,
        *,
        attempt: int | None = None,
        round_index: int | None = None,
    ) -> ExpertRecord:
        mc = self.cfg.moe
        t0 = time.perf_counter()
        attempt = len(self.history) + 1 if attempt is None else attempt
        round_index = self._accepted_count if round_index is None else round_index

        infeasible = expert_feasibility(self.model, self.cfg, proposal)
        if infeasible is not None:
            record = ExpertRecord(
                attempt=attempt,
                round_index=round_index,
                proposal=proposal.to_dict(),
                layer_id=None,
                expert_id=None,
                kind=proposal.module_type,
                params_new=None,
                identity_preserved=None,
                score_before=None,
                score_after=None,
                direction=None,
                relative_improvement=None,
                accepted=False,
                rolled_back=False,
                rolled_back_digest_equal=None,
                cortex_intact=None,
                frozen_intact=None,
                trained_steps=0,
                train_loss_first=None,
                train_loss_last=None,
                reason=f"infeasible: {infeasible}",
                elapsed_s=round(time.perf_counter() - t0, 3),
                architecture=self.current_architecture(),
                checkpoint=None,
            )
            self.history.append(record)
            self.log(f"[moe] rejected before creation: {infeasible}")
            return record

        model = self.model
        model.clear_routing_override()
        sd_before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        whole_digest_before = state_dict_digest(model)
        cortex_digest_before = state_dict_digest(model.cortex)
        protected_before = _protected_digest(model)
        score_before = self.evaluate(model)
        probe = self._identity_probe_batch()

        model.eval()
        with torch.no_grad():
            logits_before = model(probe).detach().cpu()

        lid = f"d{int(proposal.after_base_depth)}"
        layer = model.moe[lid]
        expert_id = model.add_expert(lid, proposal.module_type)
        params_new = count_expert_params(layer.experts[expert_id])

        with torch.no_grad():
            logits_after = model(probe).detach().cpu()
        identity_ok = bool(torch.equal(logits_before, logits_after))
        if not identity_ok:
            model.remove_expert(lid, expert_id)
            model.load_state_dict(sd_before, strict=True)
            raise RuntimeError(
                f"expert {proposal.module_type!r} is not identity-preserving at insertion"
            )

        train_info = self.train_fn(
            model,
            lid,
            expert_id,
            int(mc.seed) + int(mc.train_steps) * (self._accepted_count + 1),
        )
        model.clear_routing_override()
        model.eval()
        cortex_intact = state_dict_digest(model.cortex) == cortex_digest_before
        frozen_intact = _protected_digest(model, skip_layer=lid, skip_expert=expert_id) == protected_before
        score_after = self.evaluate(model)
        direction = score_after["direction"]
        rel = relative_improvement(score_before["score"], score_after["score"], direction)
        accepted = bool(
            cortex_intact and frozen_intact and rel >= float(mc.min_relative_improvement)
        )

        checkpoint_path = None
        rolled_back = False
        rolled_back_digest_equal = None
        if accepted:
            self._accepted_count += 1
            arch_checkpoint = (
                self.cfg_checkpoint_dir()
                / f"round{self._accepted_count}_{proposal.module_type}_d{proposal.after_base_depth}"
            )
            checkpoint_extra = {
                "proposal": proposal.to_dict(),
                "layer_id": lid,
                "expert_id": expert_id,
                "train_info": train_info,
            }
            checkpoint_metrics = {
                "score_before": score_before["score"],
                "score_after": score_after["score"],
                "relative_improvement": rel,
                "raw_after": score_after["raw"],
            }
            if _is_unified_model(model):
                from .unified import save_unified_checkpoint

                meta = save_unified_checkpoint(
                    arch_checkpoint,
                    model,
                    self.cfg,
                    step=self._accepted_count,
                    metrics=checkpoint_metrics,
                    extra=checkpoint_extra,
                    data_fingerprint=getattr(self.data, "fingerprint", None),
                )
            else:
                meta = save_moe_checkpoint(
                    arch_checkpoint,
                    model,
                    self.cfg,
                    step=self._accepted_count,
                    metrics=checkpoint_metrics,
                    extra=checkpoint_extra,
                    data_fingerprint=getattr(self.data, "fingerprint", None),
                )
            checkpoint_path = str(arch_checkpoint)
            reason = (
                f"accepted: relative improvement {rel:.6f} >= {mc.min_relative_improvement} "
                f"(score {score_before['score']:.6f} -> {score_after['score']:.6f}), "
                f"saved {meta['kind']} checkpoint"
            )
            self.proposer.record_outcome(proposal, rel, True)
        else:
            model.remove_expert(lid, expert_id)
            model.load_state_dict(sd_before, strict=True)
            model.eval()
            with torch.no_grad():
                logits_restored = model(probe).detach().cpu()
            rolled_back_digest_equal = bool(
                state_dict_digest(model) == whole_digest_before
                and torch.equal(logits_restored, logits_before)
            )
            rolled_back = True
            if not rolled_back_digest_equal:
                raise RuntimeError("rollback did not restore the pre-creation state exactly")
            reason = (
                f"rejected: relative improvement {rel:.6f} < {mc.min_relative_improvement} "
                f"(score {score_before['score']:.6f} -> {score_after['score']:.6f}); "
                "rolled back, pre-creation state verified identical"
            )
            self.proposer.record_outcome(proposal, rel, False)

        record = ExpertRecord(
            attempt=attempt,
            round_index=round_index,
            proposal=proposal.to_dict(),
            layer_id=lid,
            expert_id=expert_id,
            kind=proposal.module_type,
            params_new=params_new,
            identity_preserved=identity_ok,
            score_before=float(score_before["score"]),
            score_after=float(score_after["score"]),
            direction=direction,
            relative_improvement=float(rel),
            accepted=accepted,
            rolled_back=rolled_back,
            rolled_back_digest_equal=rolled_back_digest_equal,
            cortex_intact=bool(cortex_intact),
            frozen_intact=bool(frozen_intact),
            trained_steps=int(train_info.get("steps", 0)),
            train_loss_first=train_info.get("loss_first"),
            train_loss_last=train_info.get("loss_last"),
            reason=reason,
            elapsed_s=round(time.perf_counter() - t0, 3),
            architecture=self.current_architecture(),
            checkpoint=checkpoint_path,
            raw_before=score_before["raw"],
            raw_after=score_after["raw"],
        )
        self.history.append(record)
        self.log(
            f"[moe] attempt {attempt} {proposal.module_type} @ layer {lid}: "
            f"score {score_before['score']:.5f} -> {score_after['score']:.5f} "
            f"rel={rel:+.5f} -> {reason}"
        )
        return record

    def set_checkpoint_dir(self, path: str | Path) -> None:
        self._checkpoint_dir = Path(path)

    def cfg_checkpoint_dir(self) -> Path:
        if not hasattr(self, "_checkpoint_dir"):
            self._checkpoint_dir = Path("runs") / "moe_checkpoints"
        self._checkpoint_dir.mkdir(parents=True, exist_ok=True)
        return self._checkpoint_dir

    def run(
        self, *, max_rounds: int | None = None, max_attempts: int | None = None
    ) -> list[ExpertRecord]:
        mc = self.cfg.moe
        max_rounds = int(mc.max_rounds if max_rounds is None else max_rounds)
        max_attempts = int(max_rounds * 2 if max_attempts is None else max_attempts)
        rejected: set[tuple[str, int]] = set()
        for rec in self.history:
            if not rec.accepted:
                rejected.add((rec.proposal["module_type"], int(rec.proposal["after_base_depth"])))
        attempts = 0
        accepted_this_call = 0
        while attempts < max_attempts and accepted_this_call < max_rounds:
            proposals = self.rank_proposals(rejected=rejected, feasible_only=True)
            if not proposals:
                break
            proposal = proposals[0]
            attempts += 1
            record = self.validate_proposal(proposal, attempt=len(self.history) + 1)
            if record.accepted:
                accepted_this_call += 1
            else:
                rejected.add((proposal.module_type, int(proposal.after_base_depth)))
        if accepted_this_call == 0 and attempts == 0:
            self.log("[moe] no feasible expert creation candidate remains")
        return list(self.history)

    def restore(self, checkpoint_path: str | Path) -> MoELM:
        if _is_unified_model(self.model):
            from .unified import load_unified_checkpoint

            model, meta = load_unified_checkpoint(checkpoint_path, self.cfg)
        else:
            model, meta = load_moe_checkpoint(checkpoint_path, self.cfg)
        self.model = model.to(self.device)
        self.log(f"[moe] restored architecture from {checkpoint_path} (step {meta['step']})")
        return self.model

    def summary(self) -> dict:
        stats = self.model.expert_stats()
        return {
            "architecture": self.current_architecture(),
            "experts": stats,
            "params_total": int(
                stats.get(
                    "total_params",
                    sum(p.numel() for p in self.model.parameters()),
                )
            ),
            "accepted": int(sum(1 for r in self.history if r.accepted)),
            "attempts": len(self.history),
            "history": [r.to_dict() for r in self.history],
            "proposer": self.proposer.stats(),
            "checkpoint_dir": str(self.cfg_checkpoint_dir()) if hasattr(self, "_checkpoint_dir") else None,
        }

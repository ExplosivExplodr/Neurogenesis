"""Unified plasticity utilities and continual adaptation helpers (Phase 6.1).

This module provides the system-level pieces around `UnifiedLM`:

- task evaluation (`evaluate_model`),
- unified checkpoint save/load (architecture + weights + optional episodic state),
- isolated subsystem adaptation:
  - Phase 3 fast-weight layers (`train_fast_weights`),
  - Phase 1 memory layers (`train_memory_layers`),
  - Phase 2 global hippocampal feedback (`train_hippocampus_feedback`),
  - Phase 4 structural slow adapter with Phase 3 slow-weight consolidation
    (`train_slow_adapter`, supporting plain / EWC / L2-SP / replay / combos and
    verified learning signals),
- helper for updating EWC state after an accepted slow-consolidation step.

All adaptation helpers freeze every parameter except the selected subsystem and
restore `requires_grad` flags afterwards, mirroring the Phase 4/5 isolation
discipline.
"""

from __future__ import annotations

import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from .checkpoint import load_checkpoint, save_checkpoint
from .config import Config
from .consolidation import uses_ewc, uses_l2sp, uses_replay
from .data.lm import load_prepared
from .data.multidomain import verify_multidomain_batch
from .data.sessions import make_sessions
from .eval import (
    evaluate_episodic,
    evaluate_language_model,
    evaluate_multidomain,
    evaluate_synthetic,
)
from .learning_eval import evaluate_sessions
from .model.unified import UnifiedLM
from .moe import task_batch, task_loss
from .train import lr_lambda


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def _task_sizes(cfg: Config) -> tuple[int, int]:
    if cfg.moe.enabled:
        batch = int(cfg.moe.batch_size)
        seq_len = int(cfg.moe.seq_len)
    else:
        batch = int(cfg.continual.batch_size) if cfg.continual.batch_size > 0 else 64
        seq_len = int(cfg.train.seq_len)
    return batch, seq_len


def evaluate_model(model: torch.nn.Module, cfg: Config, data=None, device=None) -> dict:
    """Evaluate a unified model on the configured task."""
    device = torch.device(device or "cpu")
    model.eval()
    batch, seq_len = _task_sizes(cfg)
    if cfg.data.source == "tinystories":
        if data is None:
            data = load_prepared(cfg, verify=False)
        raw = evaluate_language_model(
            model,
            data.valid_tokens,
            data.valid_token_bytes,
            seq_len=seq_len,
            batch_size=batch,
            n_windows=int(cfg.data.eval_windows),
            device=device,
        )
        score = float(raw["bpb"])
        direction = "lower"
    elif cfg.data.source == "synthetic":
        raw = evaluate_synthetic(
            model,
            cfg.data,
            n_samples=cfg.data.synthetic_eval_samples,
            batch_size=max(batch, 256),
            device=device,
        )
        score = float(raw["accuracy"])
        direction = "higher"
    elif cfg.data.source == "multidomain":
        raw = evaluate_multidomain(
            model,
            cfg.data,
            n_samples=cfg.data.multidomain_eval_samples,
            batch_size=max(batch, 128),
            device=device,
        )
        score = float(raw["accuracy"])
        direction = "higher"
    elif cfg.data.source == "sessions":
        sessions = make_sessions(cfg.data)
        per = evaluate_sessions(model, sessions, device)
        raw = {"sessions": per}
        score = float(statistics.fmean(r["accuracy"] for r in per))
        direction = "higher"
    elif cfg.data.source == "episodic":
        raw = evaluate_episodic(
            model,
            cfg.data,
            n_streams=cfg.data.episodic_eval_streams,
            n_pairs=int(cfg.data.episodic_pairs),
            batch_size=min(128, max(1, batch)),
            device=device,
        )
        score = float(raw["accuracy"])
        direction = "higher"
    else:  # pragma: no cover - config validation prevents other sources
        raise ValueError(f"unsupported data.source for unified evaluation: {cfg.data.source!r}")
    return {"score": score, "direction": direction, "raw": raw}


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
def save_unified_checkpoint(
    path: str | Path,
    model: UnifiedLM,
    cfg: Config,
    *,
    step: int,
    metrics: dict | None = None,
    extra: dict | None = None,
    data_fingerprint: str | None = None,
    include_episodic: bool = False,
) -> dict:
    """Save architecture + weights + optional hippocampal episodic state."""
    payload_extra = {"architecture": model.architecture()}
    if include_episodic and model.hippocampus is not None:
        ep = model.hippocampus.episodic_state()
        if ep is not None:
            payload_extra["episodic_state"] = ep
    if extra:
        payload_extra.update(extra)
    return save_checkpoint(
        path,
        model=model,
        config=cfg,
        kind="unified",
        step=int(step),
        tokens_seen=0,
        trainable="unified",
        data_fingerprint=data_fingerprint,
        metrics=metrics,
        extra=payload_extra,
        include_rng=False,
    )


def load_unified_checkpoint(
    path: str | Path,
    cfg: Config | None = None,
    *,
    return_extra: bool = False,
):
    """Load a `unified` checkpoint, rebuilding extras/MoE experts before loading weights."""
    payload = load_checkpoint(path)
    meta = payload["meta"]
    if meta.get("kind") != "unified":
        raise ValueError(
            f"checkpoint at {path} has kind {meta.get('kind')!r}, expected 'unified'"
        )
    state_extra = (payload["train_state"].get("extra") or {})
    arch = state_extra.get("architecture")
    if arch is None:
        raise ValueError("unified checkpoint is missing its architecture record")
    ckpt_cfg = Config.from_dict(meta["config"])
    if cfg is not None:
        for section in (
            "model",
            "memory",
            "hippocampus",
            "fast_weights",
            "structural",
            "moe",
            "unified",
        ):
            if getattr(cfg, section) != getattr(ckpt_cfg, section):
                raise ValueError(f"checkpoint {section} config differs from the supplied config")
    model = UnifiedLM.from_architecture(ckpt_cfg, arch)
    model.load_state_dict(payload["state_dict"], strict=True)
    episodic = state_extra.get("episodic_state")
    if episodic is not None and model.hippocampus is not None and model.hippocampus.use_episodic:
        model.hippocampus.load_episodic_state(episodic)
    if return_extra:
        return model, meta, state_extra
    return model, meta


# ---------------------------------------------------------------------------
# Isolated adaptation helpers
# ---------------------------------------------------------------------------
def _ordered_named_params(module: torch.nn.Module) -> tuple[list[str], list[torch.nn.Parameter]]:
    items = sorted(module.named_parameters(), key=lambda kv: kv[0])
    return [name for name, _ in items], [param for _, param in items]


def _set_requires_grad(
    model: torch.nn.Module, params: list[torch.nn.Parameter]
) -> list[tuple[torch.nn.Parameter, bool]]:
    selected = {id(p) for p in params}
    previous: list[tuple[torch.nn.Parameter, bool]] = []
    for p in model.parameters():
        previous.append((p, bool(p.requires_grad)))
        p.requires_grad_(id(p) in selected)
    return previous


def _restore_requires_grad(previous: list[tuple[torch.nn.Parameter, bool]]) -> None:
    for p, flag in previous:
        p.requires_grad_(flag)


def _verified_batch(
    cfg: Config, x: torch.Tensor, y: torch.Tensor, *, verify: bool
) -> tuple[torch.Tensor, torch.Tensor, int]:
    if not verify:
        return x, y, 0
    if cfg.data.source != "multidomain":
        return x, y, 0
    mask, rejected = verify_multidomain_batch(x, y, cfg.data.multidomain_keys)
    if rejected:
        x = x[mask]
        y = y[mask]
    return x, y, rejected


def _train_params(
    model: torch.nn.Module,
    params: list[torch.nn.Parameter],
    cfg: Config,
    domains: list[str] | None,
    *,
    data=None,
    steps: int,
    lr: float,
    warmup: int = 0,
    min_lr_ratio: float = 0.1,
    weight_decay: float = 0.0,
    grad_clip: float = 1.0,
    seed_offset: int = 0,
    verify: bool = True,
    force_routing_override: dict[str, str] | None = None,
    keep_routing_override: bool = False,
) -> dict:
    """Train only `params` on task batches from `domains`; everything else frozen."""
    if not params:
        raise RuntimeError("no trainable parameters selected")
    device = next(model.parameters()).device
    model.to(device)
    previous_grad = _set_requires_grad(model, params)
    previous_override = (
        dict(model._routing_override)
        if getattr(model, "_routing_override", None) is not None
        else None
    )
    previous_mask = getattr(model, "_forced_gate_mask", None)
    if hasattr(model, "set_routing_override") and not keep_routing_override:
        model.set_routing_override(force_routing_override)
    elif force_routing_override is not None and hasattr(model, "set_routing_override"):
        model.set_routing_override(force_routing_override)
    if hasattr(model, "set_forced_gate_mask") and not keep_routing_override:
        model.set_forced_gate_mask(None)
    opt = torch.optim.AdamW(
        params, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_lambda(s, int(warmup), int(steps), min_lr_ratio)
    )
    losses: list[float] = []
    rejected_total = 0
    model.train()
    try:
        for step in range(int(steps)):
            x, y = task_batch(cfg, data, int(seed_offset) + step, domains=domains)
            x, y = x.to(device), y.to(device)
            x, y, rejected = _verified_batch(cfg, x, y, verify=verify)
            rejected_total += rejected
            if x.numel() == 0:
                continue
            opt.zero_grad(set_to_none=True)
            loss = task_loss(model, cfg, x, y)
            losses.append(float(loss.detach().item()))
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()
            sched.step()
    finally:
        if hasattr(model, "set_routing_override") and not keep_routing_override:
            model.set_routing_override(previous_override)
        if hasattr(model, "set_forced_gate_mask") and not keep_routing_override:
            model.set_forced_gate_mask(previous_mask)
        _restore_requires_grad(previous_grad)
        model.eval()
    return {
        "steps": int(steps),
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "trainable_params": int(sum(p.numel() for p in params)),
        "rejected_samples": int(rejected_total),
    }


def train_fast_weights(
    model: UnifiedLM,
    cfg: Config,
    domains: list[str] | None = None,
    *,
    steps: int | None = None,
    lr: float | None = None,
    seed_offset: int = 0,
    verify: bool = True,
) -> dict:
    """Train only the Phase 3 fast-weight layers on `domains` (cortex/expert frozen)."""
    params = list(model.fast.parameters())
    if not params:
        raise RuntimeError("model has no fast-weight layers (fast_weights.enabled=false)")
    steps = int(cfg.moe.train_steps if steps is None else steps)
    lr = float(cfg.moe.lr if lr is None else lr)
    info = _train_params(
        model,
        params,
        cfg,
        domains,
        data=None,
        steps=steps,
        lr=lr,
        warmup=int(cfg.moe.warmup_steps),
        min_lr_ratio=float(cfg.moe.min_lr_ratio),
        weight_decay=float(cfg.moe.weight_decay),
        grad_clip=float(cfg.moe.grad_clip),
        seed_offset=seed_offset,
        verify=verify,
    )
    info["subsystem"] = "fast_weights"
    return info


def train_memory_layers(
    model: UnifiedLM,
    cfg: Config,
    domains: list[str] | None = None,
    *,
    steps: int | None = None,
    lr: float | None = None,
    seed_offset: int = 0,
    verify: bool = True,
) -> dict:
    """Train only the Phase 1 memory layers on `domains`."""
    params = list(model.memory.parameters())
    if not params:
        raise RuntimeError("model has no memory layers (memory.enabled=false)")
    steps = int(cfg.moe.train_steps if steps is None else steps)
    lr = float(cfg.moe.lr if lr is None else lr)
    info = _train_params(
        model,
        params,
        cfg,
        domains,
        data=None,
        steps=steps,
        lr=lr,
        warmup=int(cfg.moe.warmup_steps),
        min_lr_ratio=float(cfg.moe.min_lr_ratio),
        weight_decay=float(cfg.moe.weight_decay),
        grad_clip=float(cfg.moe.grad_clip),
        seed_offset=seed_offset,
        verify=verify,
    )
    info["subsystem"] = "memory"
    return info


def train_hippocampus_feedback(
    model: UnifiedLM,
    cfg: Config,
    domains: list[str] | None = None,
    *,
    steps: int | None = None,
    lr: float | None = None,
    seed_offset: int = 0,
    verify: bool = True,
) -> dict:
    """Train only the global Phase 2 hippocampus (associative feedback) on `domains`."""
    if model.hippocampus is None:
        raise RuntimeError("model has no global hippocampus (hippocampus.enabled=false)")
    params = list(model.hippocampus.parameters())
    model.clear_episodic()
    steps = int(cfg.moe.train_steps if steps is None else steps)
    lr = float(cfg.moe.lr if lr is None else lr)
    info = _train_params(
        model,
        params,
        cfg,
        domains,
        data=None,
        steps=steps,
        lr=lr,
        warmup=int(cfg.moe.warmup_steps),
        min_lr_ratio=float(cfg.moe.min_lr_ratio),
        weight_decay=float(cfg.moe.weight_decay),
        grad_clip=float(cfg.moe.grad_clip),
        seed_offset=seed_offset,
        verify=verify,
    )
    info["subsystem"] = "hippocampus"
    return info


def train_slow_adapter(
    model: UnifiedLM,
    adapter_id: str,
    cfg: Config,
    *,
    target: str,
    seen: list[str],
    state: dict | None = None,
    method: str | None = None,
    steps: int | None = None,
    lr: float | None = None,
    seed_offset: int = 0,
    verify: bool | None = None,
) -> dict:
    """Consolidate one domain into a shared Phase 4 structural slow adapter.

    Reuses the Phase 3 slow-weight consolidation discipline:
    - `plain`: no protection,
    - `ewc`: diagonal Fisher penalty toward the previous accepted reference,
    - `l2sp`: L2 penalty toward the adapter parameters at the start of the cycle,
    - `replay`: training batch mixes the target domain with all `seen` domains,
    - `ewc_replay` / `l2sp_replay`: both protection and replay.

    `state` holds the accepted EWC state: `{"ewc_fisher": {name: tensor}, "ewc_ref": {name: tensor}}`
    (CPU tensors). Returns the updated state in the result dict as `next_state`.
    """
    if adapter_id not in model.extra:
        raise KeyError(f"no structural adapter {adapter_id!r} in model.extra")
    cc = cfg.continual
    method = method or cc.method
    if method not in ("plain", "ewc", "l2sp", "replay", "ewc_replay", "l2sp_replay"):
        raise ValueError(f"unknown consolidation method: {method!r}")
    state = state or {}
    device = next(model.parameters()).device
    adapter = model.extra[adapter_id]
    names, params = _ordered_named_params(adapter)
    if not params:
        raise RuntimeError(f"adapter {adapter_id!r} has no parameters")
    steps = int(cc.steps_per_session if steps is None else steps)
    lr = float(cc.lr if lr is None else lr)
    verify = bool(cc.verify_signals if verify is None else verify)
    replay = uses_replay(method)
    use_ewc = uses_ewc(method)
    use_l2 = uses_l2sp(method)
    train_domains = list(seen) if replay else [target]

    fisher_state = state.get("ewc_fisher")
    ref_state = state.get("ewc_ref")
    fisher_pen = None
    ref_pen = None
    if use_ewc and fisher_state and ref_state:
        fisher_pen = [
            fisher_state[n].to(device=device, dtype=params[i].dtype).detach()
            for i, n in enumerate(names)
        ]
        ref_pen = [
            ref_state[n].to(device=device, dtype=params[i].dtype).detach()
            for i, n in enumerate(names)
        ]
    l2_ref = [p.detach().clone() for p in params] if use_l2 else None

    previous_grad = _set_requires_grad(model, params)
    previous_override = (
        dict(model._routing_override)
        if getattr(model, "_routing_override", None) is not None
        else None
    )
    previous_mask = getattr(model, "_forced_gate_mask", None)
    if hasattr(model, "set_routing_override"):
        model.set_routing_override(None)
    if hasattr(model, "set_forced_gate_mask"):
        model.set_forced_gate_mask(None)
    model.clear_episodic()
    opt = torch.optim.AdamW(
        params, lr=lr, betas=(0.9, 0.95), weight_decay=float(cc.weight_decay)
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: lr_lambda(s, int(cc.warmup_steps), steps, float(cc.min_lr_ratio)),
    )
    fisher_acc = [torch.zeros_like(p) for p in params] if use_ewc else None
    ewc_lam = float(cc.ewc_lambda)
    l2_lam = float(cc.l2sp_lambda)
    losses: list[float] = []
    rejected_total = 0
    model.train()
    try:
        for step in range(steps):
            x, y = task_batch(cfg, None, int(seed_offset) + step, domains=train_domains)
            x, y = x.to(device), y.to(device)
            x, y, rejected = _verified_batch(cfg, x, y, verify=verify)
            rejected_total += rejected
            if x.numel() == 0:
                continue
            opt.zero_grad(set_to_none=True)
            loss = task_loss(model, cfg, x, y)
            losses.append(float(loss.detach().item()))
            task_grads = torch.autograd.grad(loss, params, retain_graph=False)
            with torch.no_grad():
                if fisher_acc is not None:
                    for f, g in zip(fisher_acc, task_grads):
                        f.addcmul_(g, g)
                for i, (p, g) in enumerate(zip(params, task_grads)):
                    grad = g.clone()
                    if use_ewc and fisher_pen is not None and ref_pen is not None and ewc_lam > 0:
                        grad.addcmul_(fisher_pen[i], p - ref_pen[i], value=2.0 * ewc_lam)
                    if use_l2 and l2_ref is not None and l2_lam > 0:
                        grad.add_(p - l2_ref[i], alpha=2.0 * l2_lam)
                    p.grad = grad
            if cc.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, float(cc.grad_clip))
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
    finally:
        if hasattr(model, "set_routing_override"):
            model.set_routing_override(previous_override)
        if hasattr(model, "set_forced_gate_mask"):
            model.set_forced_gate_mask(previous_mask)
        _restore_requires_grad(previous_grad)
        model.eval()

    # Update EWC state (blended with the previous state) for the next cycle.
    next_state = dict(state)
    if use_ewc and fisher_acc is not None:
        denom = float(max(1, len(losses)))
        new_fisher = {n: (f / denom).detach().cpu().clone() for n, f in zip(names, fisher_acc)}
        if fisher_state:
            decay = float(cc.fisher_decay)
            blended = {}
            for n in names:
                old = fisher_state.get(n)
                new = new_fisher[n]
                blended[n] = (decay * old + (1.0 - decay) * new) if old is not None else new
            next_state["ewc_fisher"] = blended
        else:
            next_state["ewc_fisher"] = new_fisher
        next_state["ewc_ref"] = {n: p.detach().cpu().clone() for n, p in zip(names, params)}
    return {
        "subsystem": "slow_adapter",
        "adapter_id": adapter_id,
        "method": method,
        "replay_domains": train_domains,
        "steps": steps,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "trainable_params": int(sum(p.numel() for p in params)),
        "rejected_samples": int(rejected_total),
        "next_state": next_state,
    }


def slow_adapter_contribution(model: UnifiedLM, adapter_id: str) -> dict:
    """Parameter norm of a structural slow adapter (for reporting its evolution)."""
    if adapter_id not in model.extra:
        return {"present": False}
    adapter = model.extra[adapter_id]
    named = _ordered_named_params(adapter)[1]
    total = sum(float(p.detach().pow(2).sum()) for p in named) ** 0.5
    return {
        "present": True,
        "params": int(sum(p.numel() for p in named)),
        "weight_norm": float(total),
    }

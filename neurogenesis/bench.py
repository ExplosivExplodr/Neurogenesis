"""Throughput / parameter probes used to size Phase 1 runs."""

from __future__ import annotations

import statistics
import time
from pathlib import Path

import torch

from .config import Config
from .data.episodic import episodic_train_batch
from .data.lm import load_prepared, sample_lm_batch
from .data.multidomain import multidomain_train_batch
from .data.sessions import make_sessions, sample_session_batch
from .data.synthetic import synthetic_train_batch
from .model import ExpandableLM, FastWeightLM, HippocampalLM, MoELM, PlasticLM
from .seeding import configure_determinism, resolve_device, set_seed
from .train import build_model, episodic_step_loss, parameter_report, step_loss


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def probe(
    cfg: Config,
    *,
    device: str | None = None,
    warmup: int = 3,
    iters: int = 8,
    root: str | Path | None = None,
    log=print,
) -> dict:
    """Measure parameters and steady-state training step time for a config."""
    cfg = cfg.validate()
    dev = resolve_device(device or cfg.train.device)
    configure_determinism(cfg.train.deterministic, dev)
    set_seed(cfg.train.seed)
    if cfg.data.source == "local_bytes":
        raise ValueError("use the text command to run the local byte experiment")
    if iters <= 0 or warmup < 0:
        raise ValueError("iters must be positive and warmup nonnegative")
    if cfg.moe.enabled:
        model = MoELM(cfg.model, cfg.moe).to(dev)
    elif cfg.structural.enabled:
        model = ExpandableLM(cfg.model, cfg.structural).to(dev)
    else:
        model = build_model(cfg, dev)
    if cfg.train.mode != "full":
        model.freeze_cortex()
    model.train()
    params = parameter_report(model)
    if isinstance(model, MoELM):
        params.update(model.parameter_report())
    sessions = make_sessions(cfg.data) if cfg.data.source == "sessions" else None

    data = None
    if cfg.data.source == "tinystories":
        data = load_prepared(cfg, root, verify=False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)

    def compute_loss(i: int):
        if cfg.data.source == "episodic":
            batch = episodic_train_batch(cfg.data, cfg.train.batch_size, cfg.train.seed, i)
            tokens = int(batch["experiences"].numel() + batch["queries"].numel())
            return episodic_step_loss(model, cfg.data, batch, dev), tokens
        if cfg.data.source == "tinystories":
            x, y = sample_lm_batch(data.train_tokens, cfg.train.batch_size, cfg.train.seq_len, cfg.train.seed, i)
        elif cfg.data.source == "multidomain":
            x, y, _ = multidomain_train_batch(cfg.data, cfg.train.batch_size, cfg.train.seed, i)
        elif sessions is not None:
            generator = torch.Generator().manual_seed(cfg.train.seed + i)
            x, y = sample_session_batch(sessions, cfg.train.batch_size, generator)
        else:
            x, y = synthetic_train_batch(cfg.data, cfg.train.batch_size, cfg.train.seed, i)
        x, y = x.to(dev), y.to(dev)
        return step_loss(model, cfg.data.source, x, y), int(x.numel())

    times: list[float] = []
    tokens_per_step = 0
    for i in range(warmup + iters):
        _sync(dev)
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss, tokens_per_step = compute_loss(i)
        loss.backward()
        if cfg.train.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(trainable, cfg.train.grad_clip)
        optimizer.step()
        _sync(dev)
        dt = time.perf_counter() - t0
        if i >= warmup:
            times.append(dt)

    median = statistics.median(times)
    result = {
        "device": dev.type,
        "kind": (
            "moe" if isinstance(model, MoELM)
            else "expanded" if isinstance(model, ExpandableLM)
            else "hippocampal"
            if isinstance(model, HippocampalLM)
            else "fast_weight"
            if isinstance(model, FastWeightLM)
            else "plastic"
            if isinstance(model, PlasticLM)
            else "baseline"
        ),
        "trainable": "all" if cfg.train.mode == "full" else cfg.train.mode,
        "source": cfg.data.source,
        "params": params,
        "batch_size": cfg.train.batch_size,
        "seq_len": cfg.train.seq_len,
        "tokens_per_step": tokens_per_step,
        "step_time_s_median": median,
        "step_time_s_min": min(times),
        "step_time_s_max": max(times),
        "tokens_per_s": tokens_per_step / median,
        "step_time_s": times,
        "warmup": warmup,
        "iters": iters,
    }
    log(
        f"[probe] {result['kind']} device={dev.type} params={params['total'] / 1e6:.2f}M "
        f"median={median * 1000:.1f} ms/step ({result['tokens_per_s']:.0f} tok/s)"
    )
    return result

"""Throughput / parameter probes used to size Phase 1 runs."""

from __future__ import annotations

import statistics
import time
from pathlib import Path

import torch

from .config import Config
from .data.lm import load_prepared, sample_lm_batch
from .data.synthetic import synthetic_train_batch
from .model import PlasticLM
from .seeding import configure_determinism, resolve_device, set_seed
from .train import build_model, parameter_report, step_loss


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
    model = build_model(cfg, dev)
    model.train()
    params = parameter_report(model)

    data = None
    if cfg.data.source == "tinystories":
        data = load_prepared(cfg, root, verify=False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)

    def make_batch(i: int):
        if cfg.data.source == "tinystories":
            x, y = sample_lm_batch(data.train_tokens, cfg.train.batch_size, cfg.train.seq_len, cfg.train.seed, i)
        else:
            x, y = synthetic_train_batch(cfg.data, cfg.train.batch_size, cfg.train.seed, i)
        return x.to(dev), y.to(dev)

    times: list[float] = []
    tokens_per_step = 0
    for i in range(warmup + iters):
        x, y = make_batch(i)
        tokens_per_step = int(x.numel())
        _sync(dev)
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = step_loss(model, cfg.data.source, x, y)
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
        "kind": "plastic" if isinstance(model, PlasticLM) else "baseline",
        "trainable": "memory" if cfg.train.mode == "memory" else "all",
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

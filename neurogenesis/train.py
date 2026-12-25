"""Training loop for baseline ("cortex") and memory-layer runs, with resume support."""

from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

from .checkpoint import (
    check_resume_compatibility,
    load_checkpoint,
    load_into_model,
    save_checkpoint,
    state_dict_digest,
)
from .config import Config
from .data.episodic import episodic_spec, episodic_train_batch
from .data.lm import load_prepared, sample_lm_batch
from .data.multidomain import multidomain_spec, multidomain_train_batch
from .data.sessions import sessions_fingerprint
from .data.synthetic import synthetic_spec, synthetic_train_batch
from .eval import (
    evaluate_episodic,
    evaluate_language_model,
    evaluate_multidomain,
    evaluate_synthetic,
)
from .model import FastWeightLM, HippocampalLM, PlasticLM, TransformerLM, UnifiedLM
from .seeding import configure_determinism, resolve_device, set_seed


def build_model(cfg: Config, device: torch.device | None = None) -> torch.nn.Module:
    if cfg.unified.enabled:
        model: torch.nn.Module = UnifiedLM(cfg)
        if device is not None:
            model = model.to(device)
        return model
    if cfg.hippocampus.enabled:
        model: torch.nn.Module = HippocampalLM(cfg.model, cfg.hippocampus)
    elif cfg.memory.enabled:
        model = PlasticLM(cfg.model, cfg.memory)
    elif cfg.fast_weights.enabled:
        model = FastWeightLM(cfg.model, cfg.fast_weights)
    else:
        model = TransformerLM(cfg.model)
    if device is not None:
        model = model.to(device)
    return model


def parameter_report(model: torch.nn.Module) -> dict:
    total = 0
    trainable = 0
    memory = 0
    hippocampus = 0
    fast = 0
    for name, p in model.named_parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
        if name.startswith("memory."):
            memory += n
        if name.startswith("hippocampus."):
            hippocampus += n
        if name.startswith("fast."):
            fast += n
    return {
        "total": total,
        "trainable": trainable,
        "cortex": total - memory - hippocampus - fast,
        "memory": memory,
        "hippocampus": hippocampus,
        "fast_weights": fast,
    }


def lr_lambda(step: int, warmup: int, total: int, min_ratio: float) -> float:
    if warmup > 0 and step < warmup:
        return float(step + 1) / float(warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(1.0, max(0.0, progress))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def step_loss(model: torch.nn.Module, source: str, x: torch.Tensor, y: torch.Tensor):
    if source == "tinystories":
        logits, loss = model(x, y)
        return loss
    logits = model(x)
    if isinstance(logits, tuple):
        logits = logits[0]
    return F.cross_entropy(logits[:, -1, :].float(), y)


def episodic_step_loss(
    model: torch.nn.Module,
    data_cfg,
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Training loss for the episodic paired-associate task.

    HippocampalLM reads the experience sequences into its episodic store, then
    answers the queries with hippocampal feedback. A plain cortex baseline sees
    only the queries (it has no way to know the stream's associations).
    """
    exp_x = batch["experiences"].to(device)
    query_x = batch["queries"].to(device)
    answers = batch["answers"].to(device)
    n_streams = int(batch["n_streams"].item())
    n_pairs = int(batch["n_pairs"].item())
    episodic_capable = isinstance(model, HippocampalLM) or (
        getattr(model, "hippocampus", None) is not None
        and hasattr(model, "reset_episodic")
        and hasattr(model, "query_with_feedback")
    )
    if episodic_capable:
        model.reset_episodic(n_streams, device=device)
        if model.hippocampus.use_episodic:
            keys, values = model.encode_experiences(exp_x)
            model.write_experiences(
                keys.reshape(n_streams, n_pairs, -1), values.reshape(n_streams, n_pairs, -1)
            )
        _, loss = model.query_with_feedback(query_x, answers)
        return loss
    logits = model(query_x)
    if isinstance(logits, tuple):
        logits = logits[0]
    return F.cross_entropy(logits[:, -1, :].float(), answers)


def data_fingerprint_for(cfg: Config, data=None) -> str:
    if cfg.data.source == "tinystories":
        if data is None:
            raise ValueError("prepared data required for tinystories fingerprint")
        return data.fingerprint
    if cfg.data.source == "episodic":
        spec = episodic_spec(cfg.data)
        spec.update(
            {
                "episodic_pairs": int(cfg.data.episodic_pairs),
                "episodic_eval_streams": int(cfg.data.episodic_eval_streams),
            }
        )
    elif cfg.data.source == "sessions":
        return sessions_fingerprint(cfg.data)
    elif cfg.data.source == "multidomain":
        spec = multidomain_spec(cfg.data)
    else:
        spec = synthetic_spec(cfg.data)
    blob = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _check_anchor(meta: dict, cfg: Config) -> None:
    saved = meta.get("config", {})
    if meta.get("kind") != "baseline":
        raise ValueError(f"init_from must be a baseline anchor checkpoint, got kind={meta.get('kind')!r}")
    if saved.get("model") != cfg.to_dict().get("model"):
        raise ValueError("anchor checkpoint model config differs from the current config")


class _JsonlLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")


def train(
    cfg: Config,
    run_dir: str | Path,
    *,
    init_from: str | Path | None = None,
    resume: str | Path | None = None,
    stop_at: int | None = None,
    root: str | Path | None = None,
    log=print,
) -> dict:
    """Run (or resume) training. Returns a JSON-serialisable summary dictionary.

    `stop_at` halts a run after that many completed steps (for interruption tests);
    the learning-rate schedule still targets `cfg.train.steps`, so a later resume
    behaves exactly like an uninterrupted run.
    """
    cfg = cfg.validate()
    if cfg.data.source == "sessions":
        raise ValueError(
            "data.source='sessions' is the Phase 3 continual-learning task; run it with "
            "neurogenesis.consolidation.consolidate_sessions / ContinualTrainer (or scripts/run_phase3.py)"
        )
    if cfg.moe.enabled and not cfg.unified.enabled:
        raise ValueError(
            "moe.enabled models are managed through neurogenesis.moe.MoEManager / MoELM, "
            "not the baseline train() loop"
        )
    if cfg.unified.enabled:
        raise ValueError(
            "unified.enabled models are driven through neurogenesis.unified / UnifiedLM "
            "(or scripts/run_phase61.py), not the baseline train() loop"
        )
    if init_from is not None and resume is not None:
        raise ValueError("pass either init_from (fresh run from an anchor) or resume, not both")
    if cfg.train.mode in ("memory", "hippocampus", "fast") and init_from is None and resume is None:
        raise ValueError(
            f"train.mode={cfg.train.mode!r} requires --init-from <baseline checkpoint>"
        )
    if stop_at is not None and not (0 < stop_at <= cfg.train.steps):
        raise ValueError(f"stop_at must be in (0, steps], got {stop_at}")

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    train_cfg = cfg.train
    same_run = resume is not None and Path(resume).resolve() == (run_dir / "checkpoints/last").resolve()
    if not same_run and any((run_dir / name).exists() for name in
                            ("run.json", "summary.json", "metrics.jsonl", "checkpoints/last")):
        raise FileExistsError(f"existing run in {run_dir}, use --resume or choose a new directory")
    device = resolve_device(train_cfg.device)
    configure_determinism(train_cfg.deterministic, device)
    set_seed(train_cfg.seed)

    # -- data ----------------------------------------------------------------
    if cfg.data.source == "tinystories":
        data = load_prepared(cfg, root, verify=True, log=log)
        tok_vocab = int(data.meta["tokenizer"]["vocab_size"])
        if tok_vocab > cfg.model.vocab_size:
            raise ValueError(
                f"prepared tokenizer vocab ({tok_vocab}) exceeds model.vocab_size ({cfg.model.vocab_size})"
            )
        data_fingerprint = data_fingerprint_for(cfg, data)
    else:
        data = None
        data_fingerprint = data_fingerprint_for(cfg)

    # -- model / optimizer ---------------------------------------------------
    set_seed(train_cfg.seed)
    model = build_model(cfg, device)
    if cfg.hippocampus.enabled:
        kind = "hippocampal"
    elif cfg.memory.enabled:
        kind = "plastic"
    elif cfg.fast_weights.enabled:
        kind = "fast_weight"
    else:
        kind = "baseline"
    trainable_scope = "all"
    if train_cfg.mode == "memory":
        trainable_scope = "memory"
    elif train_cfg.mode == "hippocampus":
        trainable_scope = "hippocampus"
    elif train_cfg.mode == "fast":
        trainable_scope = "fast"

    start_step = 0
    tokens_seen = 0
    cortex_digest_before: str | None = None
    resumed_from: str | None = None

    if init_from is not None:
        anchor = load_checkpoint(init_from)
        _check_anchor(anchor["meta"], cfg)
        anchor_fp = anchor["meta"].get("data_fingerprint")
        if anchor_fp is not None and anchor_fp != data_fingerprint:
            log(f"[train] warning: anchor data fingerprint {anchor_fp[:12]} differs from current {data_fingerprint[:12]}")
        if hasattr(model, "load_cortex_state_dict"):
            model.load_cortex_state_dict(anchor["state_dict"])
        else:
            missing = set(model.state_dict()) ^ set(anchor["state_dict"])
            if missing:
                raise ValueError(f"anchor state_dict is incompatible with this model: {sorted(missing)}")
            model.load_state_dict(anchor["state_dict"], strict=True)
        log(f"[train] initialised from anchor {init_from} (step {anchor['meta']['step']})")

    if train_cfg.mode in ("memory", "hippocampus", "fast"):
        model.freeze_cortex()
        cortex_digest_before = state_dict_digest(model.cortex)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("no trainable parameters")
    optimizer = torch.optim.AdamW(
        trainable, lr=train_cfg.lr, betas=(0.9, 0.95), weight_decay=train_cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: lr_lambda(s, train_cfg.warmup_steps, train_cfg.steps, train_cfg.min_lr_ratio),
    )

    resume_extra: dict = {}
    if resume is not None:
        meta, train_state = load_into_model(
            resume,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            restore_rng=True,
            expected_kind=kind,
        )
        resume_extra = (train_state or {}).get("extra") or {}
        check_resume_compatibility(meta, cfg)
        if meta.get("data_fingerprint") != data_fingerprint:
            raise ValueError(
                f"resume data fingerprint {str(meta.get('data_fingerprint'))[:12]} does not match "
                f"current prepared data {data_fingerprint[:12]}"
            )
        if train_cfg.mode in ("memory", "hippocampus", "fast"):
            model.freeze_cortex()
            restored = state_dict_digest(model.cortex)
            if resume_extra.get("cortex_digest_before", restored) != restored:
                raise ValueError("resumed cortex differs from the frozen anchor")
            cortex_digest_before = restored
        start_step = int(meta["step"])
        if start_step >= (stop_at or train_cfg.steps):
            raise ValueError("resume requires a target step beyond the saved step")
        tokens_seen = int(meta["tokens_seen"])
        resumed_from = str(resume)
        log(f"[train] resumed from {resume} at step {start_step} ({tokens_seen} tokens seen)")

    params = parameter_report(model)
    log(
        f"[train] kind={kind} scope={trainable_scope} device={device.type} params={params} "
        f"mode={train_cfg.mode} steps={start_step}->{train_cfg.steps} lr={train_cfg.lr}"
    )

    if start_step == 0 or not same_run:
        run_info = {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run_dir": str(run_dir),
            "resumed_from": resumed_from,
            "config": cfg.to_dict(),
            "kind": kind,
            "trainable": trainable_scope,
            "params": params,
            "data_fingerprint": data_fingerprint,
            "init_from": str(init_from) if init_from is not None else None,
            "device": device.type,
        }
        with open(run_dir / "run.json", "w", encoding="utf-8") as f:
            json.dump(run_info, f, indent=2, sort_keys=True)

    logger = _JsonlLogger(run_dir / "metrics.jsonl")
    ckpt_path = run_dir / "checkpoints" / "last"

    best: dict = dict(resume_extra.get("best", {}))
    last_eval: dict | None = None
    running_loss = 0.0
    running_count = 0
    if resumed_from is not None:
        # Continue the logging-window loss average so resumed runs report the same train_loss.
        running_loss = float(resume_extra.get("running_loss", 0.0) or 0.0)
        running_count = int(resume_extra.get("running_count", 0) or 0)
        if last_eval is None:
            last_eval = meta.get("metrics")
    window_start = time.perf_counter()
    train_start = window_start
    tokens_at_window = tokens_seen
    # A fresh run never truncates an existing metrics stream.

    model.train()
    end_step = train_cfg.steps if stop_at is None else stop_at
    for step in range(start_step, end_step):
        lr = float(optimizer.param_groups[0]["lr"])
        optimizer.zero_grad(set_to_none=True)
        if cfg.data.source == "episodic":
            batch = episodic_train_batch(cfg.data, train_cfg.batch_size, train_cfg.seed, step)
            batch_tokens = int(batch["experiences"].numel() + batch["queries"].numel())
            loss = episodic_step_loss(model, cfg.data, batch, device)
        else:
            if cfg.data.source == "tinystories":
                x, y = sample_lm_batch(
                    data.train_tokens, train_cfg.batch_size, train_cfg.seq_len, train_cfg.seed, step
                )
                x, y = x.to(device), y.to(device)
                batch_tokens = int(y.numel())
            elif cfg.data.source == "multidomain":
                x, y, _ = multidomain_train_batch(
                    cfg.data, train_cfg.batch_size, train_cfg.seed, step
                )
                x, y = x.to(device), y.to(device)
                batch_tokens = int(x.numel())
            else:
                x, y = synthetic_train_batch(cfg.data, train_cfg.batch_size, train_cfg.seed, step)
                x, y = x.to(device), y.to(device)
                batch_tokens = int(x.numel())
            loss = step_loss(model, cfg.data.source, x, y)
        loss.backward()
        grad_norm = 0.0
        if train_cfg.grad_clip > 0:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, train_cfg.grad_clip).item())
        optimizer.step()
        scheduler.step()

        tokens_seen += batch_tokens
        running_loss += float(loss.item())
        running_count += 1
        completed = step + 1

        is_eval = completed % train_cfg.eval_every == 0 or completed == train_cfg.steps
        is_log = completed % train_cfg.log_every == 0 or completed == train_cfg.steps
        is_save = is_eval or completed % train_cfg.save_every == 0 or completed == end_step

        if not (is_eval or is_log or is_save):
            continue

        now = time.perf_counter()
        elapsed = now - train_start
        window_elapsed = now - window_start
        record: dict = {
            "step": completed,
            "tokens_seen": tokens_seen,
            "train_loss": running_loss / max(1, running_count),
            "lr": lr,
            "grad_norm": grad_norm,
            "elapsed_s": elapsed,
            "tokens_per_s": (tokens_seen - tokens_at_window) / max(window_elapsed, 1e-9),
        }

        if is_eval:
            model.eval()
            if cfg.data.source == "tinystories":
                val = evaluate_language_model(
                    model,
                    data.valid_tokens,
                    data.valid_token_bytes,
                    seq_len=train_cfg.seq_len,
                    batch_size=train_cfg.batch_size,
                    n_windows=cfg.data.eval_windows,
                    device=device,
                )
                record["val"] = val
                if "best_bpb" not in best or val["bpb"] < best["best_bpb"]:
                    best["best_bpb"] = val["bpb"]
                    best["best_step"] = completed
            elif cfg.data.source == "synthetic":
                val = evaluate_synthetic(
                    model,
                    cfg.data,
                    n_samples=cfg.data.synthetic_eval_samples,
                    batch_size=max(train_cfg.batch_size, 256),
                    device=device,
                )
                record["synthetic_eval"] = val
                if "best_accuracy" not in best or val["accuracy"] > best["best_accuracy"]:
                    best["best_accuracy"] = val["accuracy"]
                    best["best_step"] = completed
            elif cfg.data.source == "multidomain":
                val = evaluate_multidomain(
                    model,
                    cfg.data,
                    n_samples=cfg.data.multidomain_eval_samples,
                    batch_size=max(train_cfg.batch_size, 256),
                    device=device,
                )
                record["multidomain_eval"] = val
                if "best_accuracy" not in best or val["accuracy"] > best["best_accuracy"]:
                    best["best_accuracy"] = val["accuracy"]
                    best["best_step"] = completed
            else:
                val = evaluate_episodic(
                    model,
                    cfg.data,
                    n_streams=cfg.data.episodic_eval_streams,
                    n_pairs=int(cfg.data.episodic_pairs),
                    batch_size=min(128, max(1, train_cfg.batch_size)),
                    device=device,
                )
                record["episodic_eval"] = val
                if "best_accuracy" not in best or val["accuracy"] > best["best_accuracy"]:
                    best["best_accuracy"] = val["accuracy"]
                    best["best_step"] = completed
            if isinstance(model, PlasticLM):
                record["gates"] = model.gate_values()
            elif isinstance(model, HippocampalLM):
                record["hippocampus"] = model.hippocampus_stats()
            elif isinstance(model, FastWeightLM):
                record["fast_weights"] = model.gate_values()
            last_eval = {"step": completed, "train_loss": record["train_loss"]}
            for key in (
                "val",
                "synthetic_eval",
                "multidomain_eval",
                "episodic_eval",
                "gates",
                "hippocampus",
                "fast_weights",
            ):
                if key in record:
                    last_eval[key] = record[key]
            model.train()
            if "val" in record:
                log(
                    f"[eval] step {completed}: val_loss={val['loss']:.4f} val_bpb={val['bpb']:.4f} "
                    f"train_loss={record['train_loss']:.4f} lr={lr:.2e} "
                    f"({record['tokens_per_s']:.0f} tok/s)"
                )
            elif "synthetic_eval" in record:
                log(
                    f"[eval] step {completed}: synth_acc={val['accuracy']:.4f} synth_loss={val['loss']:.4f} "
                    f"train_loss={record['train_loss']:.4f} lr={lr:.2e} "
                    f"({record['tokens_per_s']:.0f} tok/s)"
                )
            elif "multidomain_eval" in record:
                per = " ".join(
                    f"{k}={v['accuracy']:.3f}" for k, v in val["per_domain"].items()
                )
                log(
                    f"[eval] step {completed}: multidomain_acc={val['accuracy']:.4f} "
                    f"multidomain_loss={val['loss']:.4f} [{per}] "
                    f"train_loss={record['train_loss']:.4f} lr={lr:.2e} "
                    f"({record['tokens_per_s']:.0f} tok/s)"
                )
            else:
                log(
                    f"[eval] step {completed}: episodic_acc={val['accuracy']:.4f} "
                    f"episodic_loss={val['loss']:.4f} train_loss={record['train_loss']:.4f} "
                    f"lr={lr:.2e} ({record['tokens_per_s']:.0f} tok/s)"
                )

        logger.write(record)
        if is_log:
            log(
                f"[train] step {completed}/{train_cfg.steps} loss={record['train_loss']:.4f} "
                f"lr={lr:.2e} grad_norm={grad_norm:.2f} tokens={tokens_seen} elapsed={elapsed:.1f}s"
            )
        if is_save:
            # Accumulator to carry into the next step after a resume. At a regular
            # eval/log boundary the uninterrupted run starts a fresh window, so the
            # carried value is zero; at a pure interruption (`--stop-at`) the window
            # continues and the partial accumulator is carried forward.
            carry_loss = 0.0 if (is_eval or is_log) else running_loss
            carry_count = 0 if (is_eval or is_log) else running_count
            extra = {
                "elapsed_s": elapsed,
                "running_loss": carry_loss,
                "running_count": carry_count,
                "best": best,
            }
            if cortex_digest_before is not None:
                extra["cortex_digest_before"] = cortex_digest_before
            save_checkpoint(
                ckpt_path,
                model=model,
                config=cfg,
                kind=kind,
                step=completed,
                tokens_seen=tokens_seen,
                trainable=trainable_scope,
                optimizer=optimizer,
                scheduler=scheduler,
                data_fingerprint=data_fingerprint,
                metrics=last_eval,
                extra=extra,
                include_rng=True,
            )
            log(f"[train] saved checkpoint -> {ckpt_path} (step {completed})")

        if is_eval or is_log:
            running_loss = 0.0
            running_count = 0
            window_start = now
            tokens_at_window = tokens_seen

    cortex_intact: bool | None = None
    if cortex_digest_before is not None:
        cortex_intact = state_dict_digest(model.cortex) == cortex_digest_before
        if not cortex_intact:
            raise RuntimeError("cortex weights changed during cortex-frozen training")

    summary = {
        "run_dir": str(run_dir),
        "kind": kind,
        "trainable": trainable_scope,
        "device": device.type,
        "params": params,
        "data_fingerprint": data_fingerprint,
        "steps_completed": end_step,
        "planned_steps": train_cfg.steps,
        "tokens_seen": tokens_seen,
        "best": best,
        "last_eval": last_eval,
        "cortex_intact": cortex_intact,
        "checkpoint": str(ckpt_path),
        "resumed_from": resumed_from,
        "init_from": str(init_from) if init_from is not None else None,
        "final_gates": model.gate_values() if isinstance(model, PlasticLM) else None,
        "hippocampus_stats": model.hippocampus_stats() if isinstance(model, HippocampalLM) else None,
        "fast_weight_stats": model.gate_values() if isinstance(model, FastWeightLM) else None,
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    log(f"[train] done: best={best}")
    return summary

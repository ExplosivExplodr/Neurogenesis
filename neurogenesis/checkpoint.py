"""Versioned, checksummed, atomically written checkpoints.

A checkpoint is a directory:

    meta.json           format version, config, step, kinds, checksums
    model.safetensors   full model state dict (cortex + memory when present)
    train_state.pt      optimizer / scheduler / RNG / metrics (optional content)

Writing goes to a sibling temporary directory which is fsynced and then swapped
into place, so a crash never leaves a half-written checkpoint at `path`.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from . import CHECKPOINT_FORMAT_VERSION, __version__
from .config import Config
from .seeding import get_rng_state

META_FILE = "meta.json"
WEIGHTS_FILE = "model.safetensors"
TRAIN_STATE_FILE = "train_state.pt"


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _fsync_file(path: Path) -> None:
    with open(path, "rb") as f:
        os.fsync(f.fileno())


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_json_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + f".tmp-{uuid.uuid4().hex[:8]}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def state_dict_digest(module: torch.nn.Module) -> str:
    """Order-independent-per-key digest of a module's parameters (for integrity checks)."""
    h = hashlib.sha256()
    for key, value in sorted(module.state_dict().items()):
        h.update(key.encode("utf-8"))
        t = value.detach().to("cpu").contiguous()
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _portable_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    # Clone every tensor: tied weights (tok_emb / lm_head) share storage, which
    # safetensors rejects; cloned copies are independent and safely serialised.
    return {
        key: value.detach().to("cpu").contiguous().clone()
        for key, value in model.state_dict().items()
    }


def save_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    config: Config,
    kind: str,
    step: int,
    tokens_seen: int,
    trainable: str = "all",
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    data_fingerprint: str | None = None,
    metrics: dict | None = None,
    extra: dict | None = None,
    include_rng: bool = True,
) -> dict:
    """Atomically write a complete checkpoint directory and return its meta dict."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise FileExistsError(f"refusing to replace a non-checkpoint path: {path}")
    if path.exists():
        entries = {p.name for p in path.iterdir()}
        if entries and entries != {META_FILE, WEIGHTS_FILE, TRAIN_STATE_FILE}:
            raise FileExistsError(f"directory contains unrelated files: {path}")
        if entries:
            verify_checkpoint(path)
    tmp = path.parent / f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    tmp.mkdir(parents=True)
    try:
        state_dict = _portable_state_dict(model)
        weights_path = tmp / WEIGHTS_FILE
        save_file(state_dict, str(weights_path))
        _fsync_file(weights_path)

        train_state = {
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "rng": get_rng_state() if include_rng else None,
            "metrics": metrics,
            "extra": extra or {},
        }
        train_state_path = tmp / TRAIN_STATE_FILE
        torch.save(train_state, str(train_state_path))
        _fsync_file(train_state_path)

        meta = {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "package_version": __version__,
            "kind": kind,
            "trainable": trainable,
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "config": config.to_dict(),
            "data_fingerprint": data_fingerprint,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "metrics": metrics,
            "files": {
                WEIGHTS_FILE: {
                    "sha256": sha256_file(weights_path),
                    "bytes": weights_path.stat().st_size,
                },
                TRAIN_STATE_FILE: {
                    "sha256": sha256_file(train_state_path),
                    "bytes": train_state_path.stat().st_size,
                },
            },
        }
        _write_json_atomic(tmp / META_FILE, meta)
        _fsync_dir(tmp)

        old: Path | None = None
        if path.exists():
            old = path.parent / f".{path.name}.old-{os.getpid()}-{uuid.uuid4().hex[:8]}"
            os.replace(path, old)
        try:
            os.replace(tmp, path)
        except BaseException:
            if old is not None and not path.exists():
                os.replace(old, path)
            raise
        if old is not None:
            shutil.rmtree(old, ignore_errors=True)
        _fsync_dir(path.parent)
        return meta
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def read_meta(path: str | Path) -> dict:
    path = Path(path)
    with open(path / META_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def verify_checkpoint(path: str | Path) -> dict:
    """Validate a checkpoint directory's format, files and checksums. Returns meta."""
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"checkpoint directory not found: {path}")
    meta_path = path / META_FILE
    if not meta_path.is_file():
        raise ValueError(f"not a checkpoint (missing {META_FILE}): {path}")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    version = meta.get("format_version")
    if version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"unsupported checkpoint format_version {version!r} "
            f"(this build reads format {CHECKPOINT_FORMAT_VERSION})"
        )
    for required in ("kind", "config", "step", "files"):
        if required not in meta:
            raise ValueError(f"checkpoint meta missing required field {required!r}")
    files = meta["files"]
    for name in (WEIGHTS_FILE, TRAIN_STATE_FILE):
        if name not in files:
            raise ValueError(f"checkpoint meta missing file record {name!r}")
        file_path = path / name
        if not file_path.is_file():
            raise ValueError(f"checkpoint file missing: {name}")
        size = file_path.stat().st_size
        if size != files[name]["bytes"]:
            raise ValueError(
                f"checkpoint file {name} size mismatch: expected {files[name]['bytes']}, got {size}"
            )
        digest = sha256_file(file_path)
        if digest != files[name]["sha256"]:
            raise ValueError(f"checkpoint file {name} failed checksum validation")
    return meta


def load_checkpoint(
    path: str | Path, *, verify_checksums: bool = True
) -> dict[str, Any]:
    """Load a checkpoint after validation. Returns meta, state_dict and train_state."""
    path = Path(path)
    meta = verify_checkpoint(path) if verify_checksums else read_meta(path)
    state_dict = load_file(str(path / WEIGHTS_FILE), device="cpu")
    train_state = torch.load(
        str(path / TRAIN_STATE_FILE), map_location="cpu", weights_only=False
    )
    return {"meta": meta, "state_dict": state_dict, "train_state": train_state}


def load_into_model(
    path: str | Path,
    model: torch.nn.Module,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    restore_rng: bool = False,
    expected_kind: str | None = None,
) -> tuple[dict, dict]:
    """Validate and load a checkpoint into an existing model/optimizer/scheduler."""
    payload = load_checkpoint(path)
    meta = payload["meta"]
    if expected_kind is not None and meta.get("kind") != expected_kind:
        raise ValueError(
            f"checkpoint at {path} has kind {meta.get('kind')!r}, expected {expected_kind!r}"
        )
    state_dict = payload["state_dict"]
    expected = model.state_dict()
    missing = set(expected) - set(state_dict)
    unexpected = set(state_dict) - set(expected)
    if missing or unexpected:
        raise ValueError(
            f"checkpoint/model mismatch (missing={sorted(missing)}, unexpected={sorted(unexpected)})"
        )
    for key, value in expected.items():
        if tuple(state_dict[key].shape) != tuple(value.shape):
            raise ValueError(
                f"checkpoint shape mismatch for {key}: "
                f"{tuple(state_dict[key].shape)} vs {tuple(value.shape)}"
            )
    model.load_state_dict(state_dict, strict=True)

    train_state = payload["train_state"]
    if optimizer is not None and train_state.get("optimizer") is not None:
        optimizer.load_state_dict(train_state["optimizer"])
    if scheduler is not None and train_state.get("scheduler") is not None:
        scheduler.load_state_dict(train_state["scheduler"])
    if restore_rng and train_state.get("rng") is not None:
        from .seeding import set_rng_state

        set_rng_state(train_state["rng"])
    return meta, train_state


def check_resume_compatibility(meta: dict, cfg: Config) -> None:
    """A resume must match model geometry, memory layout, optimiser mode and data."""
    saved = meta.get("config", {})
    problems = []
    if saved.get("model") != cfg.to_dict().get("model"):
        problems.append("model config differs")
    if saved.get("memory") != cfg.to_dict().get("memory"):
        problems.append("memory config differs")
    saved_hippocampus = saved.get("hippocampus")
    if saved_hippocampus is not None and saved_hippocampus != cfg.to_dict().get("hippocampus"):
        problems.append("hippocampus config differs")
    saved_fw = saved.get("fast_weights")
    if saved_fw is not None and saved_fw != cfg.to_dict().get("fast_weights"):
        problems.append("fast_weights config differs")
    saved_structural = saved.get("structural")
    if saved_structural is not None and saved_structural != cfg.to_dict().get("structural"):
        problems.append("structural config differs")
    saved_moe = saved.get("moe")
    if saved_moe is not None and saved_moe != cfg.to_dict().get("moe"):
        problems.append("moe config differs")
    saved_unified = saved.get("unified")
    if saved_unified is not None and saved_unified != cfg.to_dict().get("unified"):
        problems.append("unified config differs")
    saved_train = saved.get("train", {})
    for key in ("mode", "seed", "batch_size", "seq_len", "steps", "warmup_steps",
                "min_lr_ratio", "lr", "weight_decay", "grad_clip"):
        if saved_train.get(key) != cfg.to_dict()["train"].get(key):
            problems.append(f"train.{key} differs ({saved_train.get(key)!r} vs {cfg.to_dict()['train'].get(key)!r})")
    if problems:
        raise ValueError("checkpoint is not compatible for resume: " + "; ".join(problems))

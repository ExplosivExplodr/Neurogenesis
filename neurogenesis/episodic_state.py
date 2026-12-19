"""Persistence for hippocampal episodic state (Phase 2).

Parameter state is saved by `checkpoint.py`. The experience store written at
runtime is separate state: it is saved here as a small checksummed directory
(atomic write), so experiences can survive a process restart without becoming
cortical weights. Consolidation of useful experiences into cortex weights is
Phase 3 work.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from . import EPISODIC_STATE_FORMAT_VERSION
from .model import Hippocampus
from .seeding import get_rng_state

STATE_FILE = "episodic.safetensors"
META_FILE = "meta.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_episodic_state(path: str | Path, hippocampus: Hippocampus) -> dict:
    """Atomically save the hippocampus' episodic store to a checksummed directory."""
    state = hippocampus.episodic_state()
    if state is None:
        raise ValueError("hippocampus has no episodic state to save (nothing written / disabled)")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    tmp.mkdir(parents=True)
    try:
        tensors = {
            "keys": state["keys"].contiguous().clone(),
            "values": state["values"].contiguous().clone(),
        }
        state_path = tmp / STATE_FILE
        save_file(tensors, str(state_path))
        with open(state_path, "rb") as f:
            os.fsync(f.fileno())
        meta = {
            "format_version": EPISODIC_STATE_FORMAT_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "d_h": int(hippocampus.d_h),
            "n_streams": int(state["keys"].size(0)),
            "n_entries": int(state["keys"].size(1)),
            "sha256": _sha256_file(state_path),
            "bytes": state_path.stat().st_size,
        }
        meta_path = tmp / META_FILE
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        old = None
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
        return meta
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def load_episodic_state(path: str | Path, hippocampus: Hippocampus) -> dict:
    """Validate and load episodic state into a hippocampus. Returns its meta."""
    path = Path(path)
    meta_path = path / META_FILE
    if not meta_path.is_file():
        raise FileNotFoundError(f"episodic state not found: {path}")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("format_version") != EPISODIC_STATE_FORMAT_VERSION:
        raise ValueError(
            f"unsupported episodic state format_version {meta.get('format_version')!r}"
        )
    state_path = path / STATE_FILE
    if not state_path.is_file():
        raise ValueError(f"episodic state file missing: {STATE_FILE}")
    if state_path.stat().st_size != meta.get("bytes"):
        raise ValueError("episodic state file size mismatch")
    if _sha256_file(state_path) != meta.get("sha256"):
        raise ValueError("episodic state failed checksum validation")
    if int(meta.get("d_h", -1)) != int(hippocampus.d_h):
        raise ValueError(
            f"episodic state d_h={meta.get('d_h')} does not match hippocampus d_h={hippocampus.d_h}"
        )
    tensors = load_file(str(state_path), device="cpu")
    hippocampus.load_episodic_state({"keys": tensors["keys"], "values": tensors["values"]})
    return meta

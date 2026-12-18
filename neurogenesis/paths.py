"""Filesystem layout helpers."""

from __future__ import annotations

import os
from pathlib import Path

from .config import Config


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def artifacts_dir(root: str | Path | None = None) -> Path:
    """Root for downloaded raw data and prepared datasets.

    Resolution order: explicit argument, NEUROGENESIS_ARTIFACTS env var, <project>/artifacts.
    """
    if root is not None:
        return Path(root)
    env = os.environ.get("NEUROGENESIS_ARTIFACTS")
    if env:
        return Path(env)
    return project_root() / "artifacts"


def prepared_dir(cfg: Config, root: str | Path | None = None) -> Path:
    base = artifacts_dir(root) / "data"
    if cfg.data.source == "tinystories":
        return base / f"tinystories_v{cfg.model.vocab_size}"
    return base / "synthetic"

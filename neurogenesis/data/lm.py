"""Access to prepared language-modeling data and deterministic batch sampling."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..config import Config
from ..paths import prepared_dir
from .prepare import (
    META_FILE,
    TOKENIZER_FILE,
    TRAIN_TOKEN_BYTES,
    TRAIN_TOKENS,
    VALID_TOKEN_BYTES,
    VALID_TOKENS,
    sha256_file,
)


@dataclass
class PreparedData:
    meta: dict
    directory: Path
    train_tokens: np.ndarray
    valid_tokens: np.ndarray
    train_token_bytes: np.ndarray
    valid_token_bytes: np.ndarray

    @property
    def fingerprint(self) -> str:
        return self.meta["fingerprint"]


def load_prepared(
    cfg_or_dir: Config | str | Path,
    root: str | Path | None = None,
    *,
    verify: bool = True,
    log=None,
) -> PreparedData:
    """Load prepared TinyStories files, verifying checksums against meta.json."""
    if isinstance(cfg_or_dir, Config):
        directory = prepared_dir(cfg_or_dir, root)
    else:
        directory = Path(cfg_or_dir)
    meta_path = directory / META_FILE
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"prepared data not found at {directory}. Run: python -m neurogenesis prepare --config <config>"
        )
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    if verify:
        checks = {
            TOKENIZER_FILE: meta["tokenizer"]["sha256"],
            TRAIN_TOKENS: meta["train"]["sha256"],
            VALID_TOKENS: meta["valid"]["sha256"],
            TRAIN_TOKEN_BYTES: meta["train"]["token_bytes_sha256"],
            VALID_TOKEN_BYTES: meta["valid"]["token_bytes_sha256"],
        }
        for name, expected in checks.items():
            path = directory / name
            if not path.is_file():
                raise FileNotFoundError(f"prepared data file missing: {path}")
            actual = sha256_file(path)
            if actual != expected:
                raise ValueError(
                    f"prepared data file {name} failed checksum validation; re-run prepare --force"
                )
        if log is not None:
            log(f"[data] verified {directory} (fingerprint {meta['fingerprint'][:12]})")

    def _load(name: str, dtype) -> np.ndarray:
        path = directory / name
        size = path.stat().st_size
        if name.endswith(".bin") and "token_bytes" in name:
            count = meta["valid" if name.startswith("valid") else "train"]["tokens"]
            arr = np.memmap(path, dtype=dtype, mode="r", shape=(count,))
        elif name.endswith(".bin"):
            count = meta["valid" if name.startswith("valid") else "train"]["tokens"]
            arr = np.memmap(path, dtype=dtype, mode="r", shape=(count,))
        else:  # pragma: no cover
            arr = np.fromfile(path, dtype=dtype)
        if arr.nbytes != size:
            raise ValueError(f"prepared data file {name} has unexpected size {size}")
        return arr

    return PreparedData(
        meta=meta,
        directory=directory,
        train_tokens=_load(TRAIN_TOKENS, np.uint16),
        valid_tokens=_load(VALID_TOKENS, np.uint16),
        train_token_bytes=_load(TRAIN_TOKEN_BYTES, np.uint8),
        valid_token_bytes=_load(VALID_TOKEN_BYTES, np.uint8),
    )


def _sample_starts(n_tokens: int, seq_len: int, count: int, generator: torch.Generator) -> list[int]:
    span = n_tokens - seq_len - 1
    if span <= 0:
        raise ValueError(f"token stream too short ({n_tokens}) for seq_len={seq_len}")
    starts = torch.randint(0, span, (count,), generator=generator)
    return starts.tolist()


def sample_lm_batch(
    tokens: np.ndarray,
    batch_size: int,
    seq_len: int,
    seed: int,
    step: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic per-(seed, step) training batch: no sampler state to lose on resume."""
    gen = torch.Generator()
    gen.manual_seed((int(seed) * 1_000_003 + int(step) * 97 + 17) % (2**63 - 1))
    starts = _sample_starts(len(tokens), seq_len, batch_size, gen)
    x = np.empty((batch_size, seq_len), dtype=np.int64)
    y = np.empty((batch_size, seq_len), dtype=np.int64)
    for i, start in enumerate(starts):
        x[i] = tokens[start : start + seq_len]
        y[i] = tokens[start + 1 : start + seq_len + 1]
    return torch.from_numpy(x), torch.from_numpy(y)


def evalbatch_starts(n_tokens: int, seq_len: int, n_windows: int) -> list[int]:
    """Fixed, non-overlapping validation windows starting at the beginning of the stream."""
    span = n_tokens - seq_len - 1
    if span <= 0:
        raise ValueError(f"token stream too short ({n_tokens}) for seq_len={seq_len}")
    starts = []
    for i in range(n_windows):
        start = i * seq_len
        if start > span:
            break
        starts.append(start)
    if not starts:
        raise ValueError("no validation windows fit in the token stream")
    return starts


def eval_fingerprint(meta: dict) -> str:
    """Short stable fingerprint identifying the evaluation windows' source data."""
    core = {"valid_sha256": meta["valid"]["sha256"], "valid_bytes_sha256": meta["valid"]["token_bytes_sha256"]}
    blob = json.dumps(core, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()

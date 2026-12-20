"""Continual paired-associate sessions (Phase 3).

A *session* fixes a small set of associations: key token -> value token. Sessions
use disjoint keys, so learning a later session need not conflict with earlier
ones at the level of inputs — any forgetting comes from the parameter update
itself (catastrophic forgetting).

Vocabulary layout: keys `[0, K)`, values `[K, K + V)`, query marker `K + V`.
A query is the 2-token sequence `[<query>, key]`; the target is the value
associated with that key in the session. All associations are sampled once from
`data.continual_seed`, so every method and seed trains and is evaluated on the
identical session mappings.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import torch

from ..config import DataConfig


@dataclass(frozen=True)
class Session:
    index: int
    pairs: tuple[tuple[int, int], ...]  # (key token id, value token id)
    marker: int = 0  # query marker token id

    @property
    def keys(self) -> tuple[int, ...]:
        return tuple(k for k, _ in self.pairs)

    @property
    def answers(self) -> tuple[int, ...]:
        return tuple(v for _, v in self.pairs)

    def mapping(self) -> dict[int, int]:
        return {k: v for k, v in self.pairs}

    def query_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Deterministic query batch x (P, 2) [<query>, key] and targets y (P,)."""
        x = torch.tensor([[self.marker, k] for k, _ in self.pairs], dtype=torch.long)
        y = torch.tensor([v for _, v in self.pairs], dtype=torch.long)
        return x, y

    def to_dict(self) -> dict:
        return {"index": self.index, "pairs": [list(p) for p in self.pairs]}


def sessions_spec(cfg: DataConfig) -> dict:
    n_keys = int(cfg.continual_keys)
    n_values = int(cfg.continual_values)
    return {
        "n_keys": n_keys,
        "n_values": n_values,
        "n_sessions": int(cfg.continual_sessions),
        "pairs_per_session": int(cfg.continual_pairs),
        "seed": int(cfg.continual_seed),
        "query_marker": n_keys + n_values,
        "vocab_size": n_keys + n_values + 1,
        "seq_len": 2,
    }


def make_sessions(cfg: DataConfig) -> list[Session]:
    """Deterministically build the fixed session list from `data.continual_seed`."""
    spec = sessions_spec(cfg)
    n_sessions = spec["n_sessions"]
    per = spec["pairs_per_session"]
    n_keys = spec["n_keys"]
    n_values = spec["n_values"]
    if n_sessions * per > n_keys:
        raise ValueError("continual_sessions * continual_pairs cannot exceed continual_keys")
    gen = torch.Generator()
    gen.manual_seed(int(spec["seed"]))
    key_order = torch.randperm(n_keys, generator=gen).tolist()
    sessions: list[Session] = []
    for s in range(n_sessions):
        keys = key_order[s * per : (s + 1) * per]
        value_offsets = torch.randint(0, n_values, (per,), generator=gen).tolist()
        pairs = tuple((int(k), int(v + n_keys)) for k, v in zip(keys, value_offsets))
        sessions.append(Session(index=s, pairs=pairs, marker=spec["query_marker"]))
    return sessions


def sample_session_batch(
    sessions: list[Session], batch_size: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a training batch of `[<query>, key] -> value` from the given sessions."""
    if not sessions:
        raise ValueError("at least one session is required")
    marker = sessions[0].marker
    pairs = [p for s in sessions for p in s.pairs]
    idx = torch.randint(0, len(pairs), (int(batch_size),), generator=generator)
    chosen = [pairs[int(i)] for i in idx.tolist()]
    x = torch.tensor([[marker, k] for k, _ in chosen], dtype=torch.long)
    y = torch.tensor([v for _, v in chosen], dtype=torch.long)
    return x, y


def sessions_fingerprint(cfg: DataConfig) -> str:
    """Stable fingerprint of the session task (spec + the actual mappings)."""
    payload = {
        "spec": sessions_spec(cfg),
        "sessions": [s.to_dict() for s in make_sessions(cfg)],
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()

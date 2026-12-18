"""Synthetic associative-recall task used to exercise memory layers.

Sequence layout (per example), with K keys, K values, one query marker:

    k1 v1 k2 v2 ... kn vn Q k_q   ->   predict v_q

Keys are unique within an example and drawn from [0, K); values from [K, 2K);
Q is token 2K. The target is the value paired with the queried key.
"""

from __future__ import annotations

import torch

from ..config import DataConfig


def synthetic_spec(cfg: DataConfig) -> dict:
    n_keys = int(cfg.synthetic_keys)
    n_pairs = int(cfg.synthetic_pairs)
    return {
        "n_keys": n_keys,
        "n_pairs": n_pairs,
        "vocab_size": 2 * n_keys + 2,
        "query_marker": 2 * n_keys,
        "seq_len": 2 * n_pairs + 2,
    }


def sample_synthetic_batch(
    data_cfg: DataConfig, batch_size: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns x: (B, 2n+2) int64 and answer: (B,) int64 in [K, 2K)."""
    spec = synthetic_spec(data_cfg)
    n_keys, n_pairs, k = spec["n_keys"], spec["n_pairs"], spec["n_keys"]
    b = batch_size
    # Unique keys per example: random scores -> top-n_pairs indices.
    scores = torch.rand((b, k), generator=generator)
    keys = torch.topk(scores, n_pairs, dim=1).indices  # (B, n)
    values = torch.randint(0, k, (b, n_pairs), generator=generator) + k
    query_slot = torch.randint(0, n_pairs, (b,), generator=generator)
    rows = torch.arange(b)
    query_key = keys[rows, query_slot]
    answer = values[rows, query_slot]

    pair_tokens = torch.stack((keys, values), dim=-1).reshape(b, 2 * n_pairs)
    marker = torch.full((b, 1), spec["query_marker"], dtype=torch.long)
    x = torch.cat((pair_tokens, marker, query_key.unsqueeze(1)), dim=1).long()
    return x, answer.long()


def synthetic_train_batch(
    data_cfg: DataConfig, batch_size: int, seed: int, step: int
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator()
    gen.manual_seed((int(seed) * 1_000_003 + int(step) * 97 + 29) % (2**63 - 1))
    return sample_synthetic_batch(data_cfg, batch_size, gen)

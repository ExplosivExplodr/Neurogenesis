"""Episodic paired-associate recall task (Phase 2).

An *episode stream* consists of S short experiences delivered separately:

    experience i:  [key_i, value_i]            (length 2)
    ...
    queries:       [<query>, key_q] -> predict value_q   (length 2, for each pair)

Keys are unique within a stream and drawn from [0, K); values are drawn from
[K, K + V); <query> is token K + V. The correct answer depends only on the
association written from a *different* experience, so a model can only solve a
query by retrieving the stored association. Fresh random pairs are drawn for
every stream during training and evaluation, so the associations themselves
cannot be memorised in parameters.
"""

from __future__ import annotations

import torch

from ..config import DataConfig


def episodic_spec(cfg: DataConfig) -> dict:
    n_keys = int(cfg.episodic_keys)
    n_values = int(cfg.episodic_values)
    return {
        "n_keys": n_keys,
        "n_values": n_values,
        "query_marker": n_keys + n_values,
        "vocab_size": n_keys + n_values + 1,
        "seq_len": 2,
    }


def sample_episodic_streams(
    data_cfg: DataConfig,
    n_streams: int,
    n_pairs: int,
    generator: torch.Generator,
) -> dict[str, torch.Tensor]:
    """Sample `n_streams` independent streams, each with `n_pairs` experiences/queries.

    Every stream has its own pair set. Returns tensors flattened over (stream, pair):
      experiences: (n_streams * n_pairs, 2)  token ids [key, value]
      queries:     (n_streams * n_pairs, 2)  token ids [<query>, key]
      answers:     (n_streams * n_pairs,)    value token ids in [K, K + V)
    The query order within a stream is a random permutation of its pairs.
    """
    spec = episodic_spec(data_cfg)
    k, v, marker = spec["n_keys"], spec["n_values"], spec["query_marker"]
    if not (1 <= n_pairs <= k):
        raise ValueError(f"n_pairs must be in [1, n_keys={k}], got {n_pairs}")
    b, s = n_streams, n_pairs

    # Unique keys per stream: top-k over random scores.
    scores = torch.rand((b, k), generator=generator)
    keys = torch.topk(scores, s, dim=1).indices  # (B, S)
    values = torch.randint(0, v, (b, s), generator=generator)  # (B, S) offsets
    pair_tokens = torch.stack(
        (keys, values + k), dim=-1
    ).reshape(b * s, 2).long()  # [key, value]

    # Random query order within each stream.
    order = torch.argsort(torch.rand((b, s), generator=generator), dim=1)
    query_keys = torch.gather(keys, 1, order)
    query_answers = torch.gather(values, 1, order) + k
    marker_col = torch.full((b * s, 1), marker, dtype=torch.long)
    query_tokens = torch.cat((marker_col, query_keys.reshape(b * s, 1)), dim=1).long()

    return {
        "experiences": pair_tokens,
        "queries": query_tokens,
        "answers": query_answers.reshape(b * s).long(),
        "n_streams": torch.tensor(b, dtype=torch.long),
        "n_pairs": torch.tensor(s, dtype=torch.long),
    }


def episodic_train_batch(
    data_cfg: DataConfig, batch_size: int, seed: int, step: int
) -> dict[str, torch.Tensor]:
    """Deterministic per-(seed, step) training batch of streams."""
    gen = torch.Generator()
    gen.manual_seed((int(seed) * 1_000_003 + int(step) * 97 + 41) % (2**63 - 1))
    return sample_episodic_streams(data_cfg, batch_size, int(data_cfg.episodic_pairs), gen)

"""Multi-domain synthetic task used for MoE specialization (Phase 5).

Every example has the same layout as the Phase 1 synthetic recall task:

    k1 v1 k2 v2 ... kn vn  <domain marker>  q  ->  answer

Keys live in `[0, K)`, values in `[K, 2K)`. A domain marker token (`2K + idx`)
tells the model which of three rules applies to the final query token (a key):

- `recall`   (marker `2K`):   answer the value paired with `q`.
- `first`    (marker `2K+1`): answer the value of the first displayed pair.
- `repeat`   (marker `2K+2`): answer `q` itself (copy the query key).

The marker makes the domains distinguishable from the input alone, so a
router can learn which expert to assign to which rule while specialized experts
learn the rule itself. `vocab_size = 2 * K + 4` (ids `0 .. 2K+2` are used, one
padding id).
"""

from __future__ import annotations

import torch

from ..config import DataConfig

ALL_DOMAINS = ("recall", "first", "repeat")
DOMAIN_INDEX = {name: i for i, name in enumerate(ALL_DOMAINS)}


def multidomain_spec(cfg: DataConfig) -> dict:
    n_keys = int(cfg.multidomain_keys)
    n_pairs = int(cfg.multidomain_pairs)
    domains = list(cfg.multidomain_domains)
    markers = {name: 2 * n_keys + DOMAIN_INDEX[name] for name in domains}
    return {
        "n_keys": n_keys,
        "n_pairs": n_pairs,
        "domains": domains,
        "markers": markers,
        "vocab_size": 2 * n_keys + 4,
        "seq_len": 2 * n_pairs + 2,
    }


def sample_multidomain_batch(
    data_cfg: DataConfig,
    batch_size: int,
    generator: torch.Generator,
    domains: list[str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `x` (B, 2n+2), `answer` (B,) and canonical `domain_id` (B,)."""
    spec = multidomain_spec(data_cfg)
    n_keys = spec["n_keys"]
    n_pairs = spec["n_pairs"]
    allowed = list(domains) if domains is not None else list(spec["domains"])
    if not allowed:
        raise ValueError("at least one domain is required")
    for name in allowed:
        if name not in DOMAIN_INDEX:
            raise ValueError(f"unknown domain {name!r}")
    b = int(batch_size)
    if b <= 0:
        raise ValueError("batch_size must be positive")

    scores = torch.rand((b, n_keys), generator=generator)
    keys = torch.topk(scores, n_pairs, dim=1).indices  # (B, n)
    values = torch.randint(0, n_keys, (b, n_pairs), generator=generator) + n_keys
    query_slot = torch.randint(0, n_pairs, (b,), generator=generator)
    choice = torch.randint(0, len(allowed), (b,), generator=generator)
    domain_names = [allowed[int(i)] for i in choice.tolist()]
    domain_id = torch.tensor([DOMAIN_INDEX[name] for name in domain_names], dtype=torch.long)

    rows = torch.arange(b)
    marker = torch.tensor(
        [2 * n_keys + DOMAIN_INDEX[name] for name in domain_names], dtype=torch.long
    )
    query_token = keys[rows, query_slot]
    answer = torch.empty(b, dtype=torch.long)
    for i, name in enumerate(domain_names):
        if name == "recall":
            answer[i] = values[rows[i], query_slot[i]]
        elif name == "first":
            answer[i] = values[i, 0]
        else:  # repeat
            answer[i] = query_token[i]

    pair_tokens = torch.stack((keys, values), dim=-1).reshape(b, 2 * n_pairs)
    x = torch.cat((pair_tokens, marker.unsqueeze(1), query_token.unsqueeze(1)), dim=1).long()
    return x, answer.long(), domain_id


def multidomain_train_batch(
    data_cfg: DataConfig,
    batch_size: int,
    seed: int,
    step: int,
    domains: list[str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator()
    gen.manual_seed((int(seed) * 1_000_003 + int(step) * 97 + 53) % (2**63 - 1))
    return sample_multidomain_batch(data_cfg, batch_size, gen, domains=domains)

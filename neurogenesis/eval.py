"""Evaluation metrics: validation loss / bits-per-byte and synthetic recall accuracy."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .config import DataConfig
from .data.lm import evalbatch_starts
from .data.multidomain import DOMAIN_INDEX, sample_multidomain_batch, multidomain_spec
from .data.synthetic import sample_synthetic_batch, synthetic_spec


@torch.no_grad()
def evaluate_language_model(
    model: torch.nn.Module,
    tokens: np.ndarray,
    token_bytes: np.ndarray,
    *,
    seq_len: int,
    batch_size: int,
    n_windows: int,
    device: torch.device,
) -> dict:
    """Loss and bits-per-byte over fixed non-overlapping validation windows.

    bpb = total_nats / ln(2) / total_text_bytes, where the byte count of each
    target token comes from the tokenizer (EOS boundary tokens count as 0 bytes).
    Leaves the model in eval mode.
    """
    model.eval()
    if len(token_bytes) != len(tokens) or token_bytes.ndim != 1:
        raise ValueError("expected a byte length for each position in the token stream")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    starts = evalbatch_starts(len(tokens), seq_len, n_windows)
    total_nats = 0.0
    total_tokens = 0
    total_bytes = 0
    for i in range(0, len(starts), batch_size):
        chunk = starts[i : i + batch_size]
        x = np.stack([tokens[s : s + seq_len] for s in chunk]).astype(np.int64)
        y = np.stack([tokens[s + 1 : s + seq_len + 1] for s in chunk]).astype(np.int64)
        logits = model(torch.from_numpy(x).to(device))
        if isinstance(logits, tuple):
            logits = logits[0]
        yt = torch.from_numpy(y).to(device)
        nats = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(), yt.reshape(-1), reduction="sum"
        )
        total_nats += float(nats.item())
        total_tokens += int(yt.numel())
        # prepare_tinystories has already indexed the vocabulary length table by
        # token ID. The on-disk stream is position-aligned, just like tokens.
        for start in chunk:
            lengths = token_bytes[start + 1 : start + seq_len + 1]
            total_bytes += int(lengths.sum(dtype=np.int64))
    if total_bytes <= 0 or total_tokens <= 0:
        raise ValueError("evaluation produced no tokens or bytes")
    return {
        "loss": total_nats / total_tokens,
        "byte_accounting": "target_positions_v2",
        "bpb": total_nats / math.log(2) / total_bytes,
        "nats": total_nats,
        "tokens": total_tokens,
        "bytes": total_bytes,
        "windows": len(starts),
        "seq_len": int(seq_len),
    }


@torch.no_grad()
def evaluate_synthetic(
    model: torch.nn.Module,
    data_cfg: DataConfig,
    *,
    n_samples: int,
    batch_size: int,
    device: torch.device,
    seed: int = 12345,
) -> dict:
    """Accuracy and loss of the final-position answer on fixed synthetic batches.

    Data is generated from a generator seeded by `seed` alone, so every model is
    scored on the identical set of examples. Leaves the model in eval mode.
    """
    model.eval()
    if n_samples <= 0 or batch_size <= 0:
        raise ValueError("n_samples and batch_size must be positive")
    spec = synthetic_spec(data_cfg)
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    correct = 0
    total = 0
    total_nats = 0.0
    while total < n_samples:
        b = min(batch_size, n_samples - total)
        x, answer = sample_synthetic_batch(data_cfg, b, gen)
        logits = model(x.to(device))
        if isinstance(logits, tuple):
            logits = logits[0]
        last = logits[:, -1, :].float()
        ans = answer.to(device)
        total_nats += float(F.cross_entropy(last, ans, reduction="sum").item())
        correct += int((last.argmax(dim=-1) == ans).sum().item())
        total += b
    return {
        "accuracy": correct / total,
        "loss": total_nats / total,
        "samples": total,
        "seq_len": spec["seq_len"],
    }


@torch.no_grad()
def evaluate_multidomain(
    model: torch.nn.Module,
    data_cfg: DataConfig,
    *,
    n_samples: int,
    batch_size: int,
    device: torch.device,
    seed: int = 13579,
    domains: list[str] | None = None,
) -> dict:
    """Accuracy and loss of the final-position answer per multi-domain rule.

    Each domain is evaluated on its own fixed stream of examples generated from
    a generator seeded only by `seed` and the domain id, so every model is
    scored on the identical examples. Leaves the model in eval mode.
    """
    model.eval()
    spec = multidomain_spec(data_cfg)
    requested = list(domains) if domains is not None else list(spec["domains"])
    if n_samples <= 0 or batch_size <= 0 or not requested or len(requested) != len(set(requested)):
        raise ValueError("use positive sample and batch sizes and distinct, nonempty domains")
    per_domain: dict[str, dict] = {}
    total_correct = 0
    total = 0
    total_nats = 0.0
    for name in requested:
        if name not in DOMAIN_INDEX:
            raise ValueError(f"unknown domain {name!r}")
        gen = torch.Generator()
        gen.manual_seed((int(seed) * 1009 + DOMAIN_INDEX[name] * 7919 + 17) % (2**63 - 1))
        correct = 0
        seen = 0
        nats = 0.0
        while seen < int(n_samples):
            b = min(int(batch_size), int(n_samples) - seen)
            x, answer, _ = sample_multidomain_batch(data_cfg, b, gen, domains=[name])
            logits = model(x.to(device))
            if isinstance(logits, tuple):
                logits = logits[0]
            last = logits[:, -1, :].float()
            ans = answer.to(device)
            nats += float(F.cross_entropy(last, ans, reduction="sum").item())
            correct += int((last.argmax(dim=-1) == ans).sum().item())
            seen += b
        per_domain[name] = {
            "accuracy": correct / seen,
            "loss": nats / seen,
            "samples": seen,
        }
        total_correct += correct
        total_nats += nats
        total += seen
    return {
        "accuracy": total_correct / total,
        "loss": total_nats / total,
        "samples": total,
        "per_domain": per_domain,
        "seq_len": spec["seq_len"],
    }


@torch.no_grad()
def evaluate_episodic(
    model: torch.nn.Module,
    data_cfg: DataConfig,
    *,
    n_streams: int,
    n_pairs: int,
    batch_size: int,
    device: torch.device,
    seed: int = 24680,
    memory_control: str = "none",
) -> dict:
    """Accuracy and loss of episodic retrieval on freshly sampled streams.

    Streams are generated from a generator seeded only by `seed` (independent
    of the model and of training state), so every model is scored on the same
    held-out associations. No parameters are updated. Leaves the model in eval
    mode; the episodic store is left cleared afterwards.

    `memory_control="shuffle"` rotates the stored values within each stream so
    every stored association is wrong while the inputs, encoders and retrieval
    are unchanged. It is a control showing that accuracy depends on the content
    actually retrieved, not on an auxiliary cue.
    """
    from .data.episodic import sample_episodic_streams
    from .model import HippocampalLM

    if n_streams <= 0 or batch_size <= 0:
        raise ValueError("n_streams and batch_size must be positive")
    if memory_control not in ("none", "shuffle"):
        raise ValueError(f"unknown memory_control: {memory_control!r}")
    if memory_control == "shuffle" and int(n_pairs) < 2:
        raise ValueError("memory_control='shuffle' requires n_pairs >= 2")
    model.eval()
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    correct = 0
    total = 0
    total_nats = 0.0
    remaining = int(n_streams)
    while remaining > 0:
        b = min(int(batch_size), remaining)
        remaining -= b
        batch = sample_episodic_streams(data_cfg, b, n_pairs, gen)
        exp_x = batch["experiences"].to(device)
        q_x = batch["queries"].to(device)
        ans = batch["answers"].to(device)
        episodic_capable = isinstance(model, HippocampalLM) or (
            getattr(model, "hippocampus", None) is not None
            and hasattr(model, "reset_episodic")
            and hasattr(model, "query_with_feedback")
        )
        if episodic_capable:
            model.reset_episodic(b, device=device)
            if model.hippocampus.use_episodic:
                keys, values = model.encode_experiences(exp_x)
                keys = keys.reshape(b, n_pairs, -1)
                values = values.reshape(b, n_pairs, -1)
                if memory_control == "shuffle":
                    values = values.roll(1, dims=1)
                model.write_experiences(keys, values)
            logits = model.query_with_feedback(q_x)
        else:
            logits = model(q_x)
        if isinstance(logits, tuple):
            logits = logits[0]
        last = logits[:, -1, :].float()
        total_nats += float(F.cross_entropy(last, ans, reduction="sum").item())
        correct += int((last.argmax(dim=-1) == ans).sum().item())
        total += int(ans.numel())
    if hasattr(model, "clear_episodic"):
        model.clear_episodic()
    elif getattr(model, "hippocampus", None) is not None:
        model.hippocampus.clear_episodic()
    return {
        "accuracy": correct / total,
        "loss": total_nats / total,
        "streams": int(n_streams),
        "pairs": int(n_pairs),
        "queries": total,
    }

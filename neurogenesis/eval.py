"""Evaluation metrics: validation loss / bits-per-byte and synthetic recall accuracy."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .config import DataConfig
from .data.lm import evalbatch_starts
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
        total_bytes += int(np.asarray(token_bytes[y], dtype=np.int64).sum())
    if total_bytes <= 0 or total_tokens <= 0:
        raise ValueError("evaluation produced no tokens or bytes")
    return {
        "loss": total_nats / total_tokens,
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

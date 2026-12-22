"""Learning evaluation for continual learning (Phase 3).

Answers are scored from *slow weights only*: queries `[<query>, key]` are fed
straight to the model with no experiences written into any episodic/fast store,
so accuracy reflects knowledge stored in parameters. The same evaluation is
used before training a session (pre-learning accuracy / learning gain) and
after each consolidation step (retention of all earlier sessions).

Metrics:
- `learning`          accuracy on a session right after consolidating it
- `learning_gain`     post accuracy minus pre accuracy for that session
- `avg_forgetting`    mean over earlier sessions of (peak accuracy - final accuracy)
- `avg_retention`     mean over earlier sessions of final accuracy / peak accuracy
- `final_average_accuracy` mean final accuracy over all sessions
"""

from __future__ import annotations

import statistics

import torch
import torch.nn.functional as F

from .data.sessions import Session


@torch.no_grad()
def evaluate_session(model: torch.nn.Module, session: Session, device: torch.device) -> dict:
    """Accuracy and loss of `[<query>, key] -> value` recall from slow weights only."""
    was_training = model.training
    model.eval()
    try:
        if hasattr(model, "hippocampus"):
            model.hippocampus.clear_episodic()
        x, y = session.query_batch()
        x, y = x.to(device), y.to(device)
        logits = model(x)
        if isinstance(logits, tuple):
            logits = logits[0]
        last = logits[:, -1, :].float()
        loss = float(F.cross_entropy(last, y).item())
        accuracy = float((last.argmax(dim=-1) == y).float().mean().item())
    finally:
        model.train(was_training)
    return {"accuracy": accuracy, "loss": loss, "pairs": len(session.pairs)}


@torch.no_grad()
def evaluate_sessions(
    model: torch.nn.Module, sessions: list[Session], device: torch.device
) -> list[dict]:
    return [evaluate_session(model, s, device) for s in sessions]


def continual_metrics(
    history: list[list[float]], pre_accuracies: list[float] | None = None
) -> dict:
    """Summarise a continual-learning accuracy matrix.

    `history[t][j]` is accuracy on session `j` after consolidating through
    session `t` (entries with j > t are ignored). `pre_accuracies[j]` is the
    accuracy on session j before it was ever trained (for learning gain).
    """
    T = len(history)
    if T == 0:
        raise ValueError("history must be non-empty")
    for t, row in enumerate(history):
        if len(row) < t + 1:
            raise ValueError(f"history row {t} must have at least {t + 1} entries")
    n_sessions = len(history[-1])
    final = [float(x) for x in history[-1][:n_sessions]]

    learning = [float(history[t][t]) for t in range(T)]
    if pre_accuracies is not None:
        if len(pre_accuracies) != T:
            raise ValueError("pre_accuracies must have one entry per session")
        learning_gain = [learning[t] - float(pre_accuracies[t]) for t in range(T)]
        average_learning_gain = statistics.fmean(learning_gain)
    else:
        learning_gain = None
        average_learning_gain = None

    forgetting_terms = []
    retention_terms = []
    for j in range(T - 1):
        peak = max(float(history[t][j]) for t in range(j, T))
        gone = peak - final[j]
        forgetting_terms.append(gone)
        retention_terms.append(final[j] / peak if peak > 0 else 1.0)

    if forgetting_terms:
        avg_forgetting = statistics.fmean(forgetting_terms)
        avg_retention = statistics.fmean(retention_terms)
        min_retention = min(retention_terms)
        max_forgetting = max(forgetting_terms)
    else:
        avg_forgetting = 0.0
        avg_retention = 1.0
        min_retention = 1.0
        max_forgetting = 0.0

    # Backward transfer: change in earlier-session accuracy from its peak to the end.
    bwt_terms = []
    for j in range(T - 1):
        after_first = float(history[j][j])
        bwt_terms.append(final[j] - after_first)
    bwt = statistics.fmean(bwt_terms) if bwt_terms else 0.0

    return {
        "sessions": n_sessions,
        "final_accuracies": final,
        "final_average_accuracy": statistics.fmean(final),
        "learning": learning,
        "learning_gain": learning_gain,
        "average_learning_gain": average_learning_gain,
        "avg_forgetting": avg_forgetting,
        "max_forgetting": max_forgetting,
        "avg_retention": avg_retention,
        "min_retention": min_retention,
        "backward_transfer": bwt,
        "history": [[float(x) for x in row[: t + 1]] for t, row in enumerate(history)],
    }

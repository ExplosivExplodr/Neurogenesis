"""Slow-weight consolidation with catastrophic-forgetting protection (Phase 3).

The consolidation loop processes paired-associate sessions one at a time:

1. **Verified learning signals.** Each session produces candidate signals
   `(key, claimed_value)`. When `continual.verify_signals` is on, a signal is
   accepted only if `claimed_value` equals the session's independently known
   association; wrong or conflicting claims are rejected and never trained on.
2. **Slow-weight consolidation.** Accepted associations are fitted into the
   model's slow parameters with AdamW (cosine schedule per session).
3. **Forgetting prevention.** Depending on `continual.method`:
   - `plain`        no protection
   - `ewc`          diagonal empirical Fisher (accumulated online over the session's
                    task-loss gradients; blended across sessions with `fisher_decay`)
                    anchoring parameters at the previous session end:
                    `lambda * sum_i F_i (theta_i - theta*_i)^2`
   - `l2sp`         L2 penalty toward the parameters at the start of the session
                    (`lambda * sum_i (theta_i - theta*_i)^2`)
   - `replay`       experience replay: the session's batch mixes verified pairs
                    from all previous sessions
   - `ewc_replay`, `l2sp_replay`  combinations of the above
4. **Evaluation.** After each session every session seen so far is scored from slow
   weights only (`neurogenesis.learning_eval`), giving learning, retention and
   forgetting metrics and a full accuracy history.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .config import Config
from .data.sessions import Session, make_sessions
from .learning_eval import continual_metrics, evaluate_sessions
from .seeding import set_seed
from .train import lr_lambda

METHODS = ("plain", "ewc", "l2sp", "replay", "ewc_replay", "l2sp_replay")


def uses_ewc(method: str) -> bool:
    return method in ("ewc", "ewc_replay")


def uses_l2sp(method: str) -> bool:
    return method in ("l2sp", "l2sp_replay")


def uses_replay(method: str) -> bool:
    return method in ("replay", "ewc_replay", "l2sp_replay")


def verify_signals(
    session: Session, signals: list[tuple[int, int]] | list[list[int]]
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Split candidate `(key, claimed_value)` signals into (accepted, rejected).

    A signal is accepted only if the key belongs to the session and the claimed
    value equals the independently known association. Duplicate signals are
    each checked; contradictions are therefore rejected rather than trained on.
    """
    mapping = session.mapping()
    accepted: list[tuple[int, int]] = []
    rejected: list[tuple[int, int]] = []
    for raw in signals:
        if len(raw) != 2:
            raise ValueError(f"signal must be (key, value), got {raw!r}")
        key, claimed = int(raw[0]), int(raw[1])
        if key in mapping and mapping[key] == claimed:
            accepted.append((key, claimed))
        else:
            rejected.append((key, claimed))
    return accepted, rejected


@dataclass
class SessionTrainResult:
    session: int
    accepted_signals: int
    rejected_signals: int
    steps: int
    task_loss_first: float
    task_loss_last: float
    replay_pairs: int
    fisher_norm: float
    configured_method: str
    effective_method: str


@dataclass
class ContinualResult:
    method: str
    history: list[list[float]]
    pre_accuracies: list[float]
    metrics: dict
    sessions: list[Session]
    session_results: list[dict] = field(default_factory=list)
    config: dict = field(default_factory=dict)


def _query_batch_from_pairs(pairs: list[tuple[int, int]], marker: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.tensor([[marker, k] for k, _ in pairs], dtype=torch.long)
    y = torch.tensor([v for _, v in pairs], dtype=torch.long)
    return x, y


def _penalty(params, fisher, ref, lam: float, mode: str):
    if mode == "ewc":
        if fisher is None or ref is None or lam <= 0:
            return None
        return lam * sum((f * (p - r).pow(2)).sum() for p, f, r in zip(params, fisher, ref))
    if mode == "l2sp":
        if ref is None or lam <= 0:
            return None
        return lam * sum((p - r).pow(2).sum() for p, r in zip(params, ref))
    raise ValueError(f"unknown penalty mode: {mode!r}")


class ContinualTrainer:
    """Runs the sequential session consolidation loop on a model."""

    def __init__(self, cfg: Config, model: torch.nn.Module, *, device: str | torch.device = "cpu", log=print) -> None:
        cfg = cfg.validate()
        if cfg.data.source != "sessions":
            raise ValueError("ContinualTrainer requires data.source='sessions'")
        if cfg.continual.method not in METHODS:
            raise ValueError(f"unknown continual.method: {cfg.continual.method!r}")
        self.cfg = cfg
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        self.log = log
        self.params = [p for p in model.parameters() if p.requires_grad]
        if not self.params:
            raise ValueError("model has no trainable parameters")
        self.sessions = make_sessions(cfg.data)
        self.marker = self.sessions[0].marker
        self.cc = cfg.continual

    def _trainable_snapshot(self) -> list[torch.Tensor]:
        return [p.detach().clone() for p in self.params]

    def train_session(
        self,
        session: Session,
        *,
        signals: list[tuple[int, int]] | None = None,
        replay_pairs: list[tuple[int, int]] | None = None,
        fisher: list[torch.Tensor] | None = None,
        ewc_ref: list[torch.Tensor] | None = None,
        l2sp_ref: list[torch.Tensor] | None = None,
        generator: torch.Generator | None = None,
        effective_method: str | None = None,
    ) -> tuple[SessionTrainResult, list[torch.Tensor]]:
        """Consolidate one session into slow weights. Returns (result, session Fisher)."""
        method = effective_method or self.cc.method
        candidates = list(session.pairs) if signals is None else list(signals)
        if self.cc.verify_signals:
            accepted, rejected = verify_signals(session, candidates)
        else:
            accepted = [(int(k), int(v)) for k, v in candidates]
            rejected = []
        if not accepted:
            raise ValueError(
                f"session {session.index}: no verified signals to consolidate "
                f"({len(rejected)} rejected)"
            )
        replay_pairs = list(replay_pairs or [])
        pool = accepted + replay_pairs

        self.model.train()
        opt = torch.optim.AdamW(
            self.params,
            lr=self.cc.lr,
            betas=(0.9, 0.95),
            weight_decay=self.cc.weight_decay,
        )
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: lr_lambda(s, self.cc.warmup_steps, self.cc.steps_per_session, self.cc.min_lr_ratio),
        )
        if generator is None:
            generator = torch.Generator()
            generator.manual_seed(int(self.cfg.train.seed) + 1000 * (session.index + 1))

        ewc_lambda = self.cc.ewc_lambda
        l2sp_lambda = self.cc.l2sp_lambda
        use_ewc = uses_ewc(method)
        use_l2 = uses_l2sp(method)

        fisher_acc = [torch.zeros_like(p) for p in self.params]
        losses: list[float] = []
        steps = self.cc.steps_per_session
        for step in range(steps):
            idx = torch.randint(0, len(pool), (self.cc.batch_size,), generator=generator)
            chosen = [pool[int(i)] for i in idx.tolist()]
            x, y = _query_batch_from_pairs(chosen, self.marker)
            x, y = x.to(self.device), y.to(self.device)
            logits = self.model(x)
            if isinstance(logits, tuple):
                logits = logits[0]
            task_loss = F.cross_entropy(logits[:, -1, :].float(), y)
            losses.append(float(task_loss.detach().item()))

            # Task-loss gradient (also used for the online Fisher estimate).
            task_grads = torch.autograd.grad(task_loss, self.params, retain_graph=True)
            for f, g in zip(fisher_acc, task_grads):
                f.add_(g.detach().pow(2) / steps)

            penalty_losses = []
            if use_ewc:
                pen = _penalty(self.params, fisher, ewc_ref, ewc_lambda, "ewc")
                if pen is not None:
                    penalty_losses.append(pen)
            if use_l2 and l2sp_ref is not None and l2sp_lambda > 0:
                pen = _penalty(self.params, None, l2sp_ref, l2sp_lambda, "l2sp")
                if pen is not None:
                    penalty_losses.append(pen)

            grads = list(task_grads)
            for pen in penalty_losses:
                pen_grads = torch.autograd.grad(pen, self.params, retain_graph=False)
                grads = [g + pg for g, pg in zip(grads, pen_grads)]
            if self.cc.grad_clip > 0:
                total_norm = torch.sqrt(sum((g.detach().pow(2).sum() for g in grads), torch.zeros(())))
                clip_coef = self.cc.grad_clip / (total_norm + 1e-6)
                if clip_coef < 1.0:
                    grads = [g * clip_coef for g in grads]
            for p, g in zip(self.params, grads):
                p.grad = g
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

        fisher_norm = float(torch.sqrt(sum(f.pow(2).sum() for f in fisher_acc)).item())
        result = SessionTrainResult(
            session=session.index,
            accepted_signals=len(accepted),
            rejected_signals=len(rejected),
            steps=steps,
            task_loss_first=losses[0] if losses else float("nan"),
            task_loss_last=losses[-1] if losses else float("nan"),
            replay_pairs=len(replay_pairs),
            fisher_norm=fisher_norm,
            configured_method=self.cc.method,
            effective_method=method,
        )
        return result, fisher_acc

    def run(
        self,
        *,
        signals_per_session: list[list[tuple[int, int]]] | None = None,
        method: str | None = None,
        log=None,
    ) -> ContinualResult:
        """Process all sessions in order. Returns a ContinualResult."""
        log = log or self.log
        method = method or self.cc.method
        if method not in METHODS:
            raise ValueError(f"unknown continual method: {method!r}")
        set_seed(int(self.cfg.train.seed))
        use_ewc = uses_ewc(method)
        use_l2 = uses_l2sp(method)
        use_replay = uses_replay(method)

        fisher: list[torch.Tensor] | None = None
        ewc_ref: list[torch.Tensor] | None = None
        history: list[list[float]] = []
        pre_accuracies: list[float] = []
        session_results: list[dict] = []
        replay_pool: list[tuple[int, int]] = []
        replay_rng = random.Random(self.cfg.train.seed)
        capacity = self.cc.replay_capacity
        observed = 0

        for i, session in enumerate(self.sessions):
            # Accuracy on this session before it is trained (learning-gain baseline).
            pre_accuracies.append(evaluate_sessions(self.model, [session], self.device)[0]["accuracy"])

            signals = None
            if signals_per_session is not None:
                signals = signals_per_session[i]
            l2sp_ref = self._trainable_snapshot() if use_l2 else None
            result, new_fisher = self.train_session(
                session,
                signals=signals,
                replay_pairs=replay_pool if use_replay else None,
                fisher=fisher if use_ewc else None,
                ewc_ref=ewc_ref if use_ewc else None,
                l2sp_ref=l2sp_ref,
                effective_method=method,
            )
            row = [r["accuracy"] for r in evaluate_sessions(self.model, self.sessions[: i + 1], self.device)]
            history.append(row)
            session_results.append(
                {
                    "session": result.session,
                    "accepted_signals": result.accepted_signals,
                    "rejected_signals": result.rejected_signals,
                    "steps": result.steps,
                    "task_loss_first": result.task_loss_first,
                    "task_loss_last": result.task_loss_last,
                    "replay_pairs": result.replay_pairs,
                    "fisher_norm": result.fisher_norm,
                }
            )
            log(
                f"[consolidate] method={method} session={i} acc={[round(a, 3) for a in row]} "
                f"loss {result.task_loss_first:.3f}->{result.task_loss_last:.3f}"
            )

            if use_ewc:
                if fisher is None:
                    fisher = [f.clone() for f in new_fisher]
                else:
                    d = self.cc.fisher_decay
                    fisher = [d * old + (1.0 - d) * new for old, new in zip(fisher, new_fisher)]
                ewc_ref = self._trainable_snapshot()
            if use_replay:
                # Never backfill withheld or rejected signals from the answer key.
                supplied = list(session.pairs) if signals is None else signals
                if self.cc.verify_signals:
                    supplied, _ = verify_signals(session, supplied)
                for key, value in supplied:
                    pair = (int(key), int(value))
                    observed += 1
                    if capacity is None or len(replay_pool) < capacity:
                        replay_pool.append(pair)
                    elif capacity:
                        # Uniform reservoir over all observed signals so far.
                        slot = replay_rng.randrange(observed)
                        if slot < capacity:
                            replay_pool[slot] = pair

        metrics = continual_metrics(history, pre_accuracies)
        return ContinualResult(
            method=method,
            history=history,
            pre_accuracies=pre_accuracies,
            metrics=metrics,
            sessions=self.sessions,
            session_results=session_results,
            config=self.cfg.to_dict(),
        )


def consolidate_sessions(
    cfg: Config,
    model: torch.nn.Module,
    *,
    signals_per_session: list[list[tuple[int, int]]] | None = None,
    method: str | None = None,
    device: str | torch.device = "cpu",
    log=print,
) -> ContinualResult:
    """Convenience wrapper: run the continual loop on `model`."""
    trainer = ContinualTrainer(cfg, model, device=device, log=log)
    return trainer.run(signals_per_session=signals_per_session, method=method, log=log)

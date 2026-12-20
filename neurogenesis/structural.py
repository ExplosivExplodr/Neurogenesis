"""Structural plasticity: controlled growth, validation and rollback (Phase 4).

`ArchitectureManager` drives the structural-plasticity loop on an `ExpandableLM`:

1. The hippocampus-based `HippocampalProposer` ranks candidate module insertions
   (`module_type`, `after_base_depth`) from cortical + hippocampal tap analysis
   and previously validated outcomes.
2. The manager filters candidates through hard budgets (`max_new_params`,
   `max_extra_modules`, `max_layer_increase`, allowed types/depths).
3. A feasible candidate is inserted identity-preservingly; the insertion is
   numerically checked (logits must be bitwise unchanged before training).
4. Only the new module is trained for `structural.train_steps`; the cortex and
   previously accepted modules are frozen and the cortex digest is checked.
5. The candidate is accepted only if the validation metric improves relatively
   by at least `structural.min_relative_improvement`. Accepted growth is saved
   as an `expanded` checkpoint.
6. Rejected growth is rolled back: the module is removed, the pre-growth state
   is restored and verified bitwise identical (whole-model digest + probe logits).
"""

from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .checkpoint import load_checkpoint, save_checkpoint, state_dict_digest
from .config import Config
from .data.lm import load_prepared, sample_lm_batch
from .data.sessions import make_sessions
from .data.synthetic import synthetic_train_batch
from .eval import evaluate_episodic, evaluate_language_model, evaluate_synthetic
from .learning_eval import evaluate_sessions
from .model.structural import (
    ExpandableLM,
    count_module_params,
    make_structural_module,
)
from .proposer import HippocampalProposer, Proposal
from .seeding import set_seed
from .train import lr_lambda

PROBE_STEP = 9_000_000


# ---------------------------------------------------------------------------
# Built-in task evaluation and candidate training
# ---------------------------------------------------------------------------
def _resolve_data(cfg: Config, data=None, root=None):
    if cfg.data.source == "tinystories" and data is None:
        data = load_prepared(cfg, root, verify=False)
    return data


def evaluate_model(model: torch.nn.Module, cfg: Config, data=None, device=None) -> dict:
    """Evaluate `model` on the configured task. Returns score, direction and raw metrics."""
    device = torch.device(device or "cpu")
    model.eval()
    sc = cfg.structural
    if cfg.data.source == "tinystories":
        if data is None:
            raise ValueError("data is required for tinystories evaluation")
        raw = evaluate_language_model(
            model,
            data.valid_tokens,
            data.valid_token_bytes,
            seq_len=sc.seq_len,
            batch_size=sc.batch_size,
            n_windows=sc.eval_windows,
            device=device,
        )
        score = float(raw["bpb"])
        direction = "lower"
    elif cfg.data.source == "synthetic":
        raw = evaluate_synthetic(
            model,
            cfg.data,
            n_samples=cfg.data.synthetic_eval_samples,
            batch_size=max(sc.batch_size, 256),
            device=device,
        )
        score = float(raw["accuracy"])
        direction = "higher"
    elif cfg.data.source == "sessions":
        sessions = make_sessions(cfg.data)
        per = evaluate_sessions(model, sessions, device)
        raw = {"sessions": per}
        score = float(statistics.fmean(r["accuracy"] for r in per))
        direction = "higher"
    elif cfg.data.source == "episodic":
        raw = evaluate_episodic(
            model,
            cfg.data,
            n_streams=cfg.data.episodic_eval_streams,
            n_pairs=int(cfg.data.episodic_pairs),
            batch_size=min(128, max(1, sc.batch_size)),
            device=device,
        )
        score = float(raw["accuracy"])
        direction = "higher"
    else:  # pragma: no cover - DataConfig validation prevents other sources
        raise ValueError(f"unsupported data.source for structural evaluation: {cfg.data.source!r}")
    return {"score": score, "direction": direction, "raw": raw}


def relative_improvement(before: float, after: float, direction: str) -> float:
    """Relative improvement of a lower-is-better or higher-is-better metric."""
    if direction == "lower":
        return (before - after) / max(abs(before), 1e-12)
    if direction == "higher":
        return (after - before) / max(abs(before), 1e-12)
    raise ValueError(f"unknown direction: {direction!r}")


def _growth_batch(cfg: Config, data, step: int):
    sc = cfg.structural
    if cfg.data.source == "tinystories":
        if data is None:
            raise ValueError("data is required for tinystories growth training")
        return sample_lm_batch(data.train_tokens, sc.batch_size, sc.seq_len, sc.seed, step)
    if cfg.data.source == "synthetic":
        return synthetic_train_batch(cfg.data, sc.batch_size, sc.seed, step)
    raise ValueError(
        "built-in candidate growth training supports data.source 'tinystories' or 'synthetic'; "
        "supply a custom train_fn for other tasks"
    )


def growth_loss(model: torch.nn.Module, cfg: Config, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if cfg.data.source == "tinystories":
        _, loss = model(x, y)
        return loss
    logits = model(x)
    if isinstance(logits, tuple):
        logits = logits[0]
    return F.cross_entropy(logits[:, -1, :].float(), y)


def train_candidate_module(
    model: ExpandableLM,
    module_ids: list[str],
    cfg: Config,
    data=None,
    device="cpu",
    seed_offset: int = 0,
    log=None,
) -> dict:
    """Train only the named extra module(s) on the configured task; everything else is frozen."""
    device = torch.device(device)
    sc = cfg.structural
    model.to(device)
    # Freeze the cortex and every other extra module; train only the selected new module(s).
    for p in model.parameters():
        p.requires_grad_(False)
    params: list[torch.nn.Parameter] = []
    for mid in module_ids:
        for p in model.extra[mid].parameters():
            p.requires_grad_(True)
            params.append(p)
    if not params:
        raise RuntimeError("no trainable parameters in the selected new module(s)")
    opt = torch.optim.AdamW(
        params, lr=sc.lr, betas=(0.9, 0.95), weight_decay=sc.weight_decay
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_lambda(s, sc.warmup_steps, sc.train_steps, sc.min_lr_ratio)
    )
    model.train()
    losses: list[float] = []
    for step in range(int(sc.train_steps)):
        x, y = _growth_batch(cfg, data, int(seed_offset) + step)
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        loss = growth_loss(model, cfg, x, y)
        losses.append(float(loss.detach().item()))
        loss.backward()
        if sc.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, sc.grad_clip)
        opt.step()
        sched.step()
    model.eval()
    return {
        "steps": int(sc.train_steps),
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "trainable_params": int(sum(p.numel() for p in params)),
    }


# ---------------------------------------------------------------------------
# Feasibility and checkpoint helpers
# ---------------------------------------------------------------------------
def proposal_feasibility(model: ExpandableLM, cfg: Config, proposal: Proposal) -> str | None:
    """Return None if `proposal` respects all controlled-creation constraints, else the reason."""
    sc = cfg.structural
    if not sc.enabled:
        return "structural.enabled=false"
    if not isinstance(model, ExpandableLM):
        return "model is not an ExpandableLM"
    if proposal.module_type not in sc.allowed_types:
        return f"module type {proposal.module_type!r} not in allowed_types {sc.allowed_types}"
    depths = sc.candidate_depths if sc.candidate_depths is not None else list(range(-1, cfg.model.n_layers))
    if int(proposal.after_base_depth) not in depths:
        return f"after_base_depth {proposal.after_base_depth} not in candidate depths {depths}"
    if len(model.extra) >= sc.max_extra_modules:
        return f"max_extra_modules reached ({sc.max_extra_modules})"
    stats = model.extra_stats()
    if (
        proposal.module_type == "transformer_layer"
        and stats["transformer_layers_added"] >= sc.max_layer_increase
    ):
        return (
            f"max_layer_increase reached ({sc.max_layer_increase}); "
            "another transformer layer would exceed the depth budget"
        )
    at_anchor = _modules_at_anchor(model, proposal.after_base_depth)
    if len(at_anchor) >= sc.max_extra_modules:
        return f"too many extra modules already attached at boundary {proposal.after_base_depth}"
    module = make_structural_module(proposal.module_type, cfg.model, sc)
    new_params = count_module_params(module)
    if new_params > sc.max_new_params:
        return f"module would add {new_params} params > max_new_params {sc.max_new_params}"
    return None


def _modules_at_anchor(model: ExpandableLM, after_base_depth: int) -> list[str]:
    """Extra modules whose insertion anchor is `after_base_depth` (stack order)."""
    if after_base_depth == -1:
        position = 0
    else:
        token = f"base:{after_base_depth}"
        if token not in model.stack:
            return []
        position = model.stack.index(token) + 1
    attached: list[str] = []
    for token in model.stack[position:]:
        if token.startswith("base:"):
            break
        attached.append(token.split(":", 1)[1])
    return attached


def save_expanded_checkpoint(
    path: str | Path,
    model: ExpandableLM,
    cfg: Config,
    *,
    step: int,
    metrics: dict | None = None,
    extra: dict | None = None,
    data_fingerprint: str | None = None,
) -> dict:
    payload_extra = {"architecture": model.architecture()}
    if extra:
        payload_extra.update(extra)
    return save_checkpoint(
        path,
        model=model,
        config=cfg,
        kind="expanded",
        step=int(step),
        tokens_seen=0,
        trainable="new_modules",
        data_fingerprint=data_fingerprint,
        metrics=metrics,
        extra=payload_extra,
        include_rng=False,
    )


def load_expanded_checkpoint(path: str | Path, cfg: Config | None = None) -> tuple[ExpandableLM, dict]:
    """Load an `expanded` checkpoint, rebuilding the architecture before loading weights."""
    payload = load_checkpoint(path)
    meta = payload["meta"]
    if meta.get("kind") != "expanded":
        raise ValueError(f"checkpoint at {path} has kind {meta.get('kind')!r}, expected 'expanded'")
    arch = (payload["train_state"].get("extra") or {}).get("architecture")
    if arch is None:
        raise ValueError("expanded checkpoint is missing its architecture record")
    ckpt_cfg = Config.from_dict(meta["config"])
    if cfg is not None:
        if cfg.model != ckpt_cfg.model:
            raise ValueError("checkpoint model config differs from the supplied config")
        if cfg.structural != ckpt_cfg.structural:
            raise ValueError("checkpoint structural config differs from the supplied config")
    model = ExpandableLM.from_architecture(ckpt_cfg.model, ckpt_cfg.structural, arch)
    model.load_state_dict(payload["state_dict"], strict=True)
    return model, meta


# ---------------------------------------------------------------------------
# Growth record and validation manager
# ---------------------------------------------------------------------------
@dataclass
class GrowthRecord:
    attempt: int
    round_index: int
    proposal: dict
    module_id: str | None
    params_new: int | None
    identity_preserved: bool | None
    score_before: float | None
    score_after: float | None
    direction: str | None
    relative_improvement: float | None
    accepted: bool
    rolled_back: bool
    rolled_back_digest_equal: bool | None
    cortex_intact: bool | None
    trained_steps: int
    train_loss_first: float | None
    train_loss_last: float | None
    reason: str
    elapsed_s: float
    architecture: dict
    checkpoint: str | None
    raw_before: dict | None = None
    raw_after: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class ArchitectureManager:
    """Runs proposal -> controlled growth -> training -> validation -> accept/rollback."""

    def __init__(
        self,
        model: ExpandableLM,
        cfg: Config,
        *,
        data=None,
        root=None,
        device="cpu",
        log=print,
        evaluate_fn=None,
        train_fn=None,
    ) -> None:
        cfg = cfg.validate()
        if not cfg.structural.enabled:
            raise ValueError("ArchitectureManager requires structural.enabled=true")
        if not isinstance(model, ExpandableLM):
            raise TypeError("ArchitectureManager requires an ExpandableLM")
        self.cfg = cfg
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.log = log
        self.data = _resolve_data(cfg, data, root)
        self.evaluate_fn = evaluate_fn or (
            lambda m: evaluate_model(m, cfg, self.data, self.device)
        )
        self.train_fn = train_fn or (
            lambda m, module_ids, seed_offset: train_candidate_module(
                m, module_ids, cfg, self.data, self.device, seed_offset=seed_offset
            )
        )
        self.proposer = HippocampalProposer(cfg.model, cfg.structural)
        self.history: list[GrowthRecord] = []
        self._accepted_count = 0

    # -- helpers ------------------------------------------------------------
    def current_architecture(self) -> dict:
        return self.model.architecture()

    def evaluate(self, model=None) -> dict:
        return self.evaluate_fn(model if model is not None else self.model)

    def _probe_batch(self) -> torch.Tensor:
        sc = self.cfg.structural
        seq_len = min(int(sc.probe_seq_len), int(self.cfg.model.max_seq_len))
        if self.cfg.data.source == "tinystories":
            x, _ = sample_lm_batch(
                self.data.train_tokens, sc.probe_batch_size, seq_len, sc.seed, PROBE_STEP
            )
        elif self.cfg.data.source == "synthetic":
            x, _ = synthetic_train_batch(self.cfg.data, sc.probe_batch_size, sc.seed, PROBE_STEP)
        else:
            raise ValueError(
                "the built-in proposer probe requires data.source 'tinystories' or 'synthetic'"
            )
        return x.to(self.device)

    def _identity_probe_batch(self) -> torch.Tensor:
        sc = self.cfg.structural
        seq_len = min(int(sc.seq_len), int(sc.probe_seq_len), int(self.cfg.model.max_seq_len))
        batch = min(max(1, int(sc.probe_batch_size)), 8)
        if self.cfg.data.source == "tinystories":
            x, _ = sample_lm_batch(
                self.data.train_tokens, batch, seq_len, sc.seed, PROBE_STEP + 1
            )
        elif self.cfg.data.source == "synthetic":
            x, _ = synthetic_train_batch(self.cfg.data, batch, sc.seed, PROBE_STEP + 1)
        else:
            raise ValueError(
                "the built-in identity probe requires data.source 'tinystories' or 'synthetic'"
            )
        return x.to(self.device)

    def rank_proposals(self, rejected: set[tuple[str, int]] | None = None, *, feasible_only: bool = True) -> list[Proposal]:
        proposals = self.proposer.propose(self.model, self._probe_batch(), rejected=rejected)
        if feasible_only:
            proposals = [p for p in proposals if proposal_feasibility(self.model, self.cfg, p) is None]
        return proposals

    # -- validation ---------------------------------------------------------
    def validate_proposal(self, proposal: Proposal, *, attempt: int | None = None, round_index: int | None = None) -> GrowthRecord:
        """Try one structural proposal with identity check, training, validation and rollback."""
        sc = self.cfg.structural
        t0 = time.perf_counter()
        attempt = len(self.history) + 1 if attempt is None else attempt
        round_index = self._accepted_count if round_index is None else round_index

        infeasible = proposal_feasibility(self.model, self.cfg, proposal)
        if infeasible is not None:
            record = GrowthRecord(
                attempt=attempt,
                round_index=round_index,
                proposal=proposal.to_dict(),
                module_id=None,
                params_new=None,
                identity_preserved=None,
                score_before=None,
                score_after=None,
                direction=None,
                relative_improvement=None,
                accepted=False,
                rolled_back=False,
                rolled_back_digest_equal=None,
                cortex_intact=None,
                trained_steps=0,
                train_loss_first=None,
                train_loss_last=None,
                reason=f"infeasible: {infeasible}",
                elapsed_s=round(time.perf_counter() - t0, 3),
                architecture=self.current_architecture(),
                checkpoint=None,
            )
            self.history.append(record)
            self.log(f"[structure] rejected before growth: {infeasible}")
            return record

        model = self.model
        sd_before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        whole_digest_before = state_dict_digest(model)
        cortex_digest_before = state_dict_digest(model.cortex)
        score_before = self.evaluate(model)
        probe = self._identity_probe_batch()

        model.eval()
        with torch.no_grad():
            logits_before = model(probe).detach().cpu()

        module = make_structural_module(proposal.module_type, self.cfg.model, sc)
        params_new = count_module_params(module)
        module_id = model.next_module_id()
        model.insert_module(module_id, proposal.module_type, module, proposal.after_base_depth)

        with torch.no_grad():
            logits_after = model(probe).detach().cpu()
        identity_ok = bool(torch.equal(logits_before, logits_after))
        if not identity_ok:
            model.remove_module(module_id)
            model.load_state_dict(sd_before, strict=True)
            raise RuntimeError(
                f"module {proposal.module_type!r} is not identity-preserving at insertion"
            )

        train_info = self.train_fn(
            model, [module_id], int(sc.seed) + int(sc.train_steps) * (self._accepted_count + 1)
        )
        model.eval()
        cortex_intact = state_dict_digest(model.cortex) == cortex_digest_before
        score_after = self.evaluate(model)
        direction = score_after["direction"]
        rel = relative_improvement(score_before["score"], score_after["score"], direction)
        accepted = bool(cortex_intact and rel >= float(sc.min_relative_improvement))

        checkpoint_path = None
        rolled_back = False
        rolled_back_digest_equal = None
        if accepted:
            self._accepted_count += 1
            arch_checkpoint = self.cfg_checkpoint_dir() / f"round{self._accepted_count}_{proposal.module_type}_d{proposal.after_base_depth}"
            meta = save_expanded_checkpoint(
                arch_checkpoint,
                model,
                self.cfg,
                step=self._accepted_count,
                metrics={
                    "score_before": score_before["score"],
                    "score_after": score_after["score"],
                    "relative_improvement": rel,
                    "raw_after": score_after["raw"],
                },
                extra={
                    "proposal": proposal.to_dict(),
                    "module_id": module_id,
                    "train_info": train_info,
                },
                data_fingerprint=getattr(self.data, "fingerprint", None),
            )
            checkpoint_path = str(arch_checkpoint)
            reason = (
                f"accepted: relative improvement {rel:.6f} >= {sc.min_relative_improvement} "
                f"(score {score_before['score']:.6f} -> {score_after['score']:.6f}), "
                f"saved {meta['kind']} checkpoint"
            )
            self.proposer.record_outcome(proposal, rel, True)
            self.model = model
        else:
            # Roll back: remove the new module, restore the exact pre-growth weights.
            model.remove_module(module_id)
            model.load_state_dict(sd_before, strict=True)
            model.eval()
            with torch.no_grad():
                logits_restored = model(probe).detach().cpu()
            rolled_back_digest_equal = bool(
                state_dict_digest(model) == whole_digest_before
                and torch.equal(logits_restored, logits_before)
            )
            rolled_back = True
            if not rolled_back_digest_equal:
                raise RuntimeError("rollback did not restore the pre-growth state exactly")
            reason = (
                f"rejected: relative improvement {rel:.6f} < {sc.min_relative_improvement} "
                f"(score {score_before['score']:.6f} -> {score_after['score']:.6f}); "
                "rolled back, pre-growth state verified identical"
            )
            self.proposer.record_outcome(proposal, rel, False)

        record = GrowthRecord(
            attempt=attempt,
            round_index=round_index,
            proposal=proposal.to_dict(),
            module_id=module_id,
            params_new=params_new,
            identity_preserved=identity_ok,
            score_before=float(score_before["score"]),
            score_after=float(score_after["score"]),
            direction=direction,
            relative_improvement=float(rel),
            accepted=accepted,
            rolled_back=rolled_back,
            rolled_back_digest_equal=rolled_back_digest_equal,
            cortex_intact=bool(cortex_intact),
            trained_steps=int(train_info.get("steps", 0)),
            train_loss_first=train_info.get("loss_first"),
            train_loss_last=train_info.get("loss_last"),
            reason=reason,
            elapsed_s=round(time.perf_counter() - t0, 3),
            architecture=self.current_architecture(),
            checkpoint=checkpoint_path,
            raw_before=score_before["raw"],
            raw_after=score_after["raw"],
        )
        self.history.append(record)
        self.log(
            f"[structure] attempt {attempt} {proposal.module_type} @ base depth "
            f"{proposal.after_base_depth}: score {score_before['score']:.5f} -> "
            f"{score_after['score']:.5f} rel={rel:+.5f} -> {reason}"
        )
        return record

    # -- checkpoint directory for accepted architectures ---------------------
    def set_checkpoint_dir(self, path: str | Path) -> None:
        self._checkpoint_dir = Path(path)

    def cfg_checkpoint_dir(self) -> Path:
        if not hasattr(self, "_checkpoint_dir"):
            self._checkpoint_dir = Path("runs") / "structure_checkpoints"
        self._checkpoint_dir.mkdir(parents=True, exist_ok=True)
        return self._checkpoint_dir

    # -- loop ---------------------------------------------------------------
    def run(
        self,
        *,
        max_rounds: int | None = None,
        max_attempts: int | None = None,
    ) -> list[GrowthRecord]:
        """Propose, validate and accept/reject until the round or attempt budget is used."""
        sc = self.cfg.structural
        max_rounds = int(sc.max_rounds if max_rounds is None else max_rounds)
        max_attempts = int(max_rounds * 2 if max_attempts is None else max_attempts)
        rejected: set[tuple[str, int]] = set()
        # Previously rejected actions stay excluded on later calls with the same manager.
        for rec in self.history:
            if not rec.accepted:
                rejected.add((rec.proposal["module_type"], int(rec.proposal["after_base_depth"])))
        attempts = 0
        accepted_this_call = 0
        while attempts < max_attempts and accepted_this_call < max_rounds:
            # Stop if the hard caps make any further growth impossible.
            if len(self.model.extra) >= sc.max_extra_modules:
                break
            proposals = self.rank_proposals(rejected=rejected, feasible_only=True)
            if not proposals:
                break
            proposal = proposals[0]
            attempts += 1
            record = self.validate_proposal(proposal, attempt=len(self.history) + 1)
            if record.accepted:
                accepted_this_call += 1
            else:
                rejected.add((proposal.module_type, int(proposal.after_base_depth)))
        if accepted_this_call == 0 and attempts == 0:
            self.log("[structure] no feasible growth candidate remains")
        return list(self.history)

    def restore(self, checkpoint_path: str | Path) -> ExpandableLM:
        """Roll back the managed architecture to a previously saved `expanded` checkpoint."""
        model, meta = load_expanded_checkpoint(checkpoint_path, self.cfg)
        self.model = model.to(self.device)
        self.log(f"[structure] restored architecture from {checkpoint_path} (step {meta['step']})")
        return self.model

    def summary(self) -> dict:
        stats = self.model.extra_stats()
        return {
            "architecture": self.current_architecture(),
            "extra": stats,
            "params_total": int(sum(p.numel() for p in self.model.parameters())),
            "accepted": int(sum(1 for r in self.history if r.accepted)),
            "attempts": len(self.history),
            "history": [r.to_dict() for r in self.history],
            "proposer": self.proposer.stats(),
            "checkpoint_dir": str(self.cfg_checkpoint_dir()) if hasattr(self, "_checkpoint_dir") else None,
        }

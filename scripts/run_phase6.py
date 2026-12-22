#!/usr/bin/env python3
"""Phase 6: bounded continual learning on the Phase 5 multi-domain stream.

Run from the repo root: python scripts/run_phase6.py --seeds 0 1 2
See docs/phase6_report.md for the protocol, controls and interpretation.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from neurogenesis.checkpoint import load_checkpoint, state_dict_digest
from neurogenesis.config import Config, apply_overrides, load_config
from neurogenesis.data.multidomain import multidomain_train_batch
from neurogenesis.eval import evaluate_multidomain
from neurogenesis.model import MoELM
from neurogenesis.moe import (
    expert_feasibility, load_moe_checkpoint, save_moe_checkpoint, train_expert, train_router,
)
from neurogenesis.proposer import Proposal
from neurogenesis.seeding import configure_determinism, set_seed
from neurogenesis.train import train

MODES = ("adaptive", "frozen", "shared", "mlp")
LAYER = "d-1"
KIND = "transformer_layer"
VALIDATION_SEED = 64101
TEST_SEED = 64102


def experiment_config(seed: int, mode: str, steps: int) -> Config:
    if mode not in MODES or steps < 1 or not 0 <= seed < 2**31:
        raise ValueError("invalid mode, step count or seed")
    router = "mlp" if mode == "mlp" else "hippocampal"
    return apply_overrides(load_config(ROOT / "configs/moe_specialization.yaml"), [
        f"moe.seed={seed}", f"moe.router={router}", "moe.initial_kinds=[transformer_layer]",
        f"moe.train_steps={steps}", f"moe.router_steps={steps}",
        f"moe.warmup_steps={steps // 10}", f"moe.router_warmup_steps={steps // 10}",
    ])


def evaluate(model, cfg, domains, seed):
    return evaluate_multidomain(
        model, cfg.data, n_samples=cfg.data.multidomain_eval_samples, batch_size=128,
        device=torch.device("cpu"), seed=seed, domains=domains,
    )["per_domain"]


def decide(before, after, peaks, target, min_gain, tolerance):
    """Use only validation data. Protect peaks so small losses cannot accumulate."""
    if any(not math.isfinite(row[k]) for row in after.values() for k in ("loss", "accuracy")):
        return "nonfinite"
    for name, row in after.items():
        floor = max(peaks.get(name, 0.0), before[name]["accuracy"]) - tolerance
        if row["accuracy"] < floor:
            return f"regression:{name}"
    old = before[target]["loss"]
    gain = old - after[target]["loss"]
    if gain <= 0 or gain < min_gain * old:
        return "insufficient_gain"
    if fmean(r["loss"] for r in after.values()) >= fmean(r["loss"] for r in before.values()):
        return "no_mean_gain"
    return "accepted"


def propose(model, cfg, mode, target, seen, assigned, cycle, probe):
    """Fit a disposable candidate. No optimizer ever sees live model parameters."""
    mc = cfg.moe
    candidate = MoELM.from_architecture(cfg.model, mc, model.architecture())
    candidate.load_state_dict(model.state_dict())
    candidate.eval()
    eid = assigned.get(target)
    if mode == "shared" or not assigned:
        eid = "e0"
    if eid is None:
        proposal = Proposal(KIND, -1, 0.0, 0.0, {"domain": target})
        reason = expert_feasibility(candidate, cfg, proposal)
        if reason:
            return None, None, reason
        eid = candidate.add_expert(LAYER, KIND)
        candidate.eval()
        with torch.no_grad():
            if not torch.equal(model(probe), candidate(probe)):
                raise RuntimeError("insertion changed predictions before training")

    # Use separate ranges for anchor, expert and replay updates on every cycle.
    offset = 100_000 + cycle * (mc.train_steps + mc.router_steps)
    train_expert(candidate, LAYER, eid, cfg, domains=[target], seed_offset=offset)
    if mode != "frozen":
        train_router(candidate, cfg, domains=seen, seed_offset=offset + mc.train_steps)
    weights = candidate.state_dict()
    for name, tensor in model.state_dict().items():
        if name.startswith(f"moe.{LAYER}.experts.{eid}."):
            continue
        if mode != "frozen" and name.startswith(f"moe.{LAYER}.router."):
            continue
        if not torch.equal(tensor, weights[name]):
            raise RuntimeError(f"unexpected change to {name}")
    return candidate, eid, None


def summarize(history, domains):
    """Accuracy loss since the best post-exposure score, in [0, 1]."""
    final = history[-1]["test"]
    forgetting = {}
    for i, name in enumerate(domains):
        scores = [row["test"][name]["accuracy"] for row in history[i:]]
        forgetting[name] = max(scores) - scores[-1]
    return {
        "final_accuracy": fmean(d["accuracy"] for d in final.values()),
        "forgetting": forgetting,
        "mean_forgetting": fmean(forgetting.values()),
        "accepted": sum(r["decision"] == "accepted" for r in history),
        "parameters": history[-1]["parameters"],
    }


def run_stream(cfg, anchor, out, *, mode, cycles, tolerance=0.02, resume=False):
    """Run or extend a stream. A completed cycle is the unit of recovery."""
    domains = cfg.data.multidomain_domains
    if mode not in MODES or cycles < len(domains) or not 0 <= tolerance <= 1:
        raise ValueError("invalid mode, incomplete domain sweep or invalid tolerance")
    if cfg.moe.router != ("mlp" if mode == "mlp" else "hippocampal"):
        raise ValueError("router does not match the experiment mode")
    set_seed(cfg.moe.seed)
    model = MoELM(cfg.model, cfg.moe, create_initial=False)
    # Identical expert initialization even if router architectures consume different RNG.
    set_seed(cfg.moe.seed + 100_000)
    model.add_expert(LAYER, KIND)
    model.load_cortex_state_dict(anchor)
    model.eval()
    protocol = dict(version=1, mode=mode, tolerance=tolerance,
                    anchor_digest=state_dict_digest(model.cortex), config=cfg.to_dict())
    checkpoint = Path(out) / "last"
    if checkpoint.exists():
        if not resume:
            raise FileExistsError(f"{checkpoint} exists, use --resume or choose another --out")
        model, meta = load_moe_checkpoint(checkpoint, cfg)
        state = meta["metrics"]
        if state["protocol"] != protocol:
            raise ValueError("incompatible Phase 6 protocol or anchor")
        history = state["history"]
        if (not history or meta["step"] != len(history)
                or history[-1]["digest"] != state_dict_digest(model)
                or history[-1]["architecture"] != model.architecture()
                or state_dict_digest(model.cortex) != protocol["anchor_digest"]):
            raise ValueError("checkpoint does not match its Phase 6 history")
        if len(history) > cycles:
            raise ValueError("cannot resume to a shorter horizon")
        model.eval()
    else:
        state = dict(protocol=protocol, history=[], assigned={}, peaks={},
                     baseline=evaluate(model, cfg, domains, TEST_SEED))
    history, assigned, peaks = state["history"], state["assigned"], state["peaks"]
    probe, _, _ = multidomain_train_batch(cfg.data, 8, cfg.moe.seed, 90_000)
    for cycle in range(len(history), cycles):
        set_seed(cfg.moe.seed + 1 + cycle)
        target = domains[cycle % len(domains)]
        seen = domains[:cycle + 1]
        before = evaluate(model, cfg, seen, VALIDATION_SEED)
        original = state_dict_digest(model)
        candidate, eid, reason = propose(model, cfg, mode, target, seen, assigned, cycle, probe)
        after = None
        if candidate is not None:
            after = evaluate(candidate, cfg, seen, VALIDATION_SEED)
            reason = decide(before, after, peaks, target, cfg.moe.min_relative_improvement, tolerance)
            if reason == "nonfinite":
                after = None
        if reason == "accepted":
            model = candidate
            assigned[target] = eid
        elif state_dict_digest(model) != original:
            raise RuntimeError("rejected candidate changed the live model")
        for name, row in (after if reason == "accepted" else before).items():
            peaks[name] = max(peaks.get(name, 0.0), before[name]["accuracy"], row["accuracy"])

        record = dict(cycle=cycle + 1, target=target, decision=reason, expert=eid,
                      validation_before=before, validation_candidate=after,
                      parameters=model.parameter_report()["total"], architecture=model.architecture(),
                      digest=state_dict_digest(model), test=evaluate(model, cfg, seen, TEST_SEED))
        history.append(record)
        save_moe_checkpoint(checkpoint, model, cfg, step=cycle + 1, metrics=state)
        # The next cycle actually uses the reconstructed model, even after a rejection.
        with torch.no_grad():
            logits = model(probe)
            model, _ = load_moe_checkpoint(checkpoint, cfg)
            model.eval()
            if (state_dict_digest(model) != record["digest"]
                    or model.architecture() != record["architecture"]
                    or not torch.equal(logits, model(probe))):
                raise RuntimeError("checkpoint round trip failed")
        print(f"{cfg.moe.seed} {mode} {cycle+1}/{cycles} {target}: {reason}", flush=True)
    summary = summarize(history, domains)
    summary["anchor_accuracy"] = fmean(d["accuracy"] for d in state["baseline"].values())
    summary["gain"] = summary["final_accuracy"] - summary["anchor_accuracy"]
    return {**state, "summary": summary}


def run_seed(out, seed, args):
    cfg = apply_overrides(load_config(ROOT / "configs/moe_multidomain_anchor.yaml"),
                          [f"train.seed={seed}"])
    anchor_dir = out / "anchor"
    checkpoint = anchor_dir / "checkpoints" / "last"
    if not checkpoint.exists():
        train(cfg, anchor_dir, log=lambda _: None)
    elif not args.resume:
        raise FileExistsError(f"{checkpoint} exists, use --resume or choose another --out")
    payload = load_checkpoint(checkpoint)
    if payload["meta"]["config"] != cfg.to_dict() or payload["meta"]["step"] != cfg.train.steps:
        raise ValueError("incompatible or incomplete Phase 5 anchor")
    results = {}
    for mode in args.modes:
        results[mode] = run_stream(
            experiment_config(seed, mode, args.steps), payload["state_dict"], out / mode,
            mode=mode, cycles=args.cycles, tolerance=args.tolerance, resume=args.resume,
        )
        print(mode, results[mode]["summary"], flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/phase6"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--cycles", type=int, default=9, help="one domain per cycle")
    parser.add_argument("--steps", type=int, default=200, help="updates per training stage")
    parser.add_argument("--tolerance", type=float, default=0.02, help="absolute accuracy drop")
    parser.add_argument("--resume", action="store_true", help="resume trusted local runs only")
    args = parser.parse_args()
    if args.cycles < 3 or args.steps < 1 or not 0 <= args.tolerance <= 1:
        parser.error("require cycles >= 3, steps >= 1 and tolerance in [0, 1]")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s < 2**31 for s in args.seeds):
        parser.error("seeds must be distinct nonnegative 31-bit integers")
    if len(set(args.modes)) != len(args.modes):
        parser.error("modes must be distinct")

    if (args.out / "results.json").exists() and not args.resume:
        parser.error("results already exist, use --resume or choose another --out")
    torch.set_num_threads(1)
    configure_determinism(True)
    results = {str(s): run_seed(args.out / f"seed{s}", s, args) for s in args.seeds}
    report = dict(python=platform.python_version(), torch=torch.__version__,
                  validation_seed=VALIDATION_SEED, test_seed=TEST_SEED, runs=results)
    (args.out / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()

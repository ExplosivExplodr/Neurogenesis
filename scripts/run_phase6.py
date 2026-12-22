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
from itertools import permutations
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from neurogenesis.checkpoint import load_checkpoint, state_dict_digest
from neurogenesis.config import Config, apply_overrides, load_config
from neurogenesis.data.multidomain import ALL_DOMAINS, multidomain_train_batch
from neurogenesis.eval import evaluate_multidomain
from neurogenesis.model import MoELM
from neurogenesis.moe import (
    expert_feasibility, load_moe_checkpoint, save_moe_checkpoint, train_expert, train_router,
)
from neurogenesis.proposer import Proposal
from neurogenesis.seeding import configure_determinism, set_seed
from neurogenesis.train import train

ORIGINAL_MODES = ("adaptive", "frozen", "shared", "mlp")
FIXED_MODES = ("fixed", "fixed_mlp", "fixed_frozen")
MODES = ORIGINAL_MODES + FIXED_MODES
FROZEN = ("frozen", "fixed_frozen")
LAYER = "d-1"
KIND = "transformer_layer"
VALIDATION_SEED = 64101
TEST_SEED = 64102


def experiment_config(seed: int, mode: str, steps: int) -> Config:
    if mode not in MODES or steps < 1 or not 0 <= seed < 2**31:
        raise ValueError("invalid mode, step count or seed")
    router = "mlp" if mode in ("mlp", "fixed_mlp") else "hippocampal"
    slots = len(ALL_DOMAINS) if mode in FIXED_MODES else 1
    kinds = ",".join([KIND] * slots)
    return apply_overrides(load_config(ROOT / "configs/moe_specialization.yaml"), [
        f"moe.seed={seed}", f"moe.router={router}", f"moe.initial_kinds=[{kinds}]",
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


def propose(model, cfg, mode, target, seen, assigned, cycle, probe, initial=None):
    """Fit a disposable candidate. No optimizer ever sees live model parameters."""
    mc = cfg.moe
    candidate = MoELM.from_architecture(cfg.model, mc, model.architecture())
    candidate.load_state_dict(model.state_dict())
    candidate.eval()
    eid = assigned.get(target)
    if mode in FIXED_MODES:
        # Every control allocates all slots up front, including unused identity blocks.
        eid = f"e{seen.index(target)}"
    elif mode == "shared" or not assigned:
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

    if initial is not None:
        # Include identity parameters of newly inserted experts in the reference.
        initial.update({k: v.clone() for k, v in candidate.state_dict().items()
                        if k.startswith(f"moe.{LAYER}.experts.{eid}.")
                        or k.startswith(f"moe.{LAYER}.router.")})
    # Use separate ranges for anchor, expert and replay updates on every cycle.
    offset = 100_000 + cycle * (mc.train_steps + mc.router_steps)
    train_expert(candidate, LAYER, eid, cfg, domains=[target], seed_offset=offset)
    if mode not in FROZEN:
        train_router(candidate, cfg, domains=seen, seed_offset=offset + mc.train_steps)
    weights = candidate.state_dict()
    for name, tensor in model.state_dict().items():
        if name.startswith(f"moe.{LAYER}.experts.{eid}."):
            continue
        if mode not in FROZEN and name.startswith(f"moe.{LAYER}.router."):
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


def choose_target(model, cfg, history, policy):
    """After exposure, revisit the highest-loss remaining rule once per sweep."""
    domains = cfg.data.multidomain_domains
    cycle = len(history)
    offset = cycle % len(domains)
    if policy == "ordered" or cycle < len(domains):
        return domains[offset], {}
    if policy != "loss":
        raise ValueError("unknown curriculum")
    visited = {row["target"] for row in history[cycle - offset:]}
    remaining = [d for d in domains if d not in visited]
    # Independent scheduling stream. Never consult validation or test scores.
    scores = evaluate(model, cfg, remaining, 900_000 + cycle)
    losses = {name: row["loss"] for name, row in scores.items()}
    return max(losses, key=losses.get), losses


def run_stream(cfg, anchor, out, *, mode, cycles, tolerance=0.02, resume=False,
               policy="ordered", validation_seed=VALIDATION_SEED, test_seed=TEST_SEED,
               backtrack=False):
    """Run or extend a stream. A completed cycle is the unit of recovery."""
    domains = cfg.data.multidomain_domains
    if mode not in MODES or cycles < len(domains) or not 0 <= tolerance <= 1:
        raise ValueError("invalid mode, incomplete domain sweep or invalid tolerance")
    if cfg.moe.router != ("mlp" if mode in ("mlp", "fixed_mlp") else "hippocampal"):
        raise ValueError("router does not match the experiment mode")
    if policy not in ("ordered", "loss") or validation_seed == test_seed:
        raise ValueError("invalid curriculum or overlapping evaluation seeds")
    set_seed(cfg.moe.seed)
    model = MoELM(cfg.model, cfg.moe, create_initial=False)
    # Identical expert initialization even if router architectures consume different RNG.
    set_seed(cfg.moe.seed + 100_000)
    for _ in range(len(domains) if mode in FIXED_MODES else 1):
        model.add_expert(LAYER, KIND)
    model.load_cortex_state_dict(anchor)
    model.eval()
    protocol = dict(version=1, mode=mode, tolerance=tolerance,
                    anchor_digest=state_dict_digest(model.cortex), config=cfg.to_dict())
    if (policy, validation_seed, test_seed) != ("ordered", VALIDATION_SEED, TEST_SEED):
        protocol.update(policy=policy, validation_seed=validation_seed, test_seed=test_seed)
    if backtrack:
        protocol["backtrack"] = True
    checkpoint = Path(out) / "last"
    if checkpoint.exists():
        if not resume:
            raise FileExistsError(f"{checkpoint} exists, use --resume or choose another --out")
        model, meta = load_moe_checkpoint(checkpoint, cfg)
        state = meta["metrics"]
        # Old checkpoints predate optional config fields such as replay_capacity.
        saved = state["protocol"]
        saved["config"] = Config.from_dict(saved["config"]).to_dict()
        if saved != protocol:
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
                     baseline=evaluate(model, cfg, domains, test_seed))
    history, assigned, peaks = state["history"], state["assigned"], state["peaks"]
    probe, _, _ = multidomain_train_batch(cfg.data, 8, cfg.moe.seed, 90_000)
    for cycle in range(len(history), cycles):
        set_seed(cfg.moe.seed + 1 + cycle)
        target, priorities = choose_target(model, cfg, history, policy)
        seen = domains[:cycle + 1]
        before = evaluate(model, cfg, seen, validation_seed)
        original = state_dict_digest(model)
        initial = {} if backtrack else None
        attempts = []
        candidate, eid, reason = propose(model, cfg, mode, target, seen, assigned, cycle, probe, initial)
        after = None
        if candidate is not None:
            for scale in ((1.0, 0.5, 0.25, 0.125) if backtrack else (1.0,)):
                if scale < 1.0:
                    # Halve the remaining update each time. Only disposable tensors change.
                    for key, tensor in candidate.state_dict().items():
                        if key in initial and tensor.is_floating_point():
                            tensor.lerp_(initial[key], 0.5)
                after = evaluate(candidate, cfg, seen, validation_seed)
                reason = decide(before, after, peaks, target, cfg.moe.min_relative_improvement, tolerance)
                attempts.append({"scale": scale, "decision": reason})
                if reason == "nonfinite":
                    after = None
                    break
                if reason == "accepted":
                    break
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
                      digest=state_dict_digest(model), test=evaluate(model, cfg, seen, test_seed))
        if backtrack:
            record["attempts"] = attempts
        if policy == "loss":
            record["scheduling_loss"] = priorities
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


def load_anchor(out, seed, resume):
    cfg = apply_overrides(load_config(ROOT / "configs/moe_multidomain_anchor.yaml"),
                          [f"train.seed={seed}"])
    anchor_dir = out / "anchor"
    checkpoint = anchor_dir / "checkpoints" / "last"
    if not checkpoint.exists():
        train(cfg, anchor_dir, log=lambda _: None)
    elif not resume:
        raise FileExistsError(f"{checkpoint} exists, use --resume or choose another --out")
    payload = load_checkpoint(checkpoint)
    if (Config.from_dict(payload["meta"]["config"]) != cfg
            or payload["meta"]["step"] != cfg.train.steps or payload["meta"]["kind"] != "baseline"):
        raise ValueError("incompatible or incomplete Phase 5 anchor")
    return payload["state_dict"]


def run_seed(out, seed, args):
    anchor = load_anchor(out, seed, args.resume)
    results = {}
    for mode in args.modes:
        results[mode] = run_stream(
            experiment_config(seed, mode, args.steps), anchor, out / mode,
            mode=mode, cycles=args.cycles, tolerance=args.tolerance, resume=args.resume,
        )
        print(mode, results[mode]["summary"], flush=True)
    return results


def study(args):
    """Counterbalance rule order, control expert count and separate development from test."""
    val_seed, test_seed = (65101, 65102) if args.split == "dev" else (66101, 66102)
    runs = {}
    orders = list(permutations(ALL_DOMAINS)) if args.all_orders else [ALL_DOMAINS]
    for seed in args.seeds:
        seed_dir = args.out / f"seed{seed}"
        anchor = load_anchor(seed_dir, seed, args.resume)
        for order in orders:
            key = f"seed{seed}/{'-'.join(order)}"
            runs[key] = {}
            for mode in args.modes:
                cfg = apply_overrides(experiment_config(seed, mode, args.steps), [
                    f"data.multidomain_domains=[{','.join(order)}]",
                    f"data.multidomain_eval_samples={args.samples}",
                    f"moe.batch_size={args.batch_size}",
                ])
                result = run_stream(
                    cfg, anchor, args.out / key / mode, mode=mode, cycles=args.cycles,
                    tolerance=args.tolerance, resume=args.resume, policy=args.policy,
                    validation_seed=val_seed, test_seed=test_seed, backtrack=args.backtrack,
                )
                runs[key][mode] = result
    means = {}
    for mode in args.modes:
        summaries = [run[mode]["summary"] for run in runs.values()]
        means[mode] = {k: fmean(row[k] for row in summaries) for k in
                       ("anchor_accuracy", "final_accuracy", "mean_forgetting", "accepted", "parameters")}
    return dict(split=args.split, policy=args.policy, validation_seed=val_seed, test_seed=test_seed,
                means=means, runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/phase6"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=ORIGINAL_MODES)
    parser.add_argument("--cycles", type=int, default=9, help="one domain per cycle")
    parser.add_argument("--steps", type=int, default=200, help="updates per training stage")
    parser.add_argument("--tolerance", type=float, default=0.02, help="absolute accuracy drop")
    parser.add_argument("--resume", action="store_true", help="resume trusted local runs only")
    parser.add_argument("--study", action="store_true", help="run the controlled follow-up")
    parser.add_argument("--backtrack", action="store_true", help="retry rejected updates at smaller scales")
    parser.add_argument("--all-orders", action="store_true", help="use all six initial orders")
    parser.add_argument("--policy", choices=("ordered", "loss"), default="ordered")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--samples", type=int, default=512, help="examples per rule and split")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.samples < 1 or args.batch_size < 1:
        parser.error("samples and batch size must be positive")
    if not args.study and (args.backtrack or args.all_orders or args.policy != "ordered" or args.split != "dev"
                           or args.samples != 512 or args.batch_size != 64):
        parser.error("these follow-up options require --study")
    if args.cycles < 3 or args.steps < 1 or not 0 <= args.tolerance <= 1:
        parser.error("require cycles >= 3, steps >= 1 and tolerance in [0, 1]")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s < 2**31 for s in args.seeds):
        parser.error("seeds must be distinct nonnegative 31-bit integers")
    if len(set(args.modes)) != len(args.modes):
        parser.error("modes must be distinct")

    existing = args.out / "results.json"
    if existing.exists():
        if not args.resume:
            parser.error("results already exist, use --resume or choose another --out")
        previous = json.loads(existing.read_text(encoding="utf-8"))
        if ("split" in previous) != args.study:
            parser.error("use a separate output directory for the study")
        keys = {str(s) for s in args.seeds}
        if args.study:
            orders = list(permutations(ALL_DOMAINS)) if args.all_orders else [ALL_DOMAINS]
            keys = {f"seed{s}/{'-'.join(order)}" for s in args.seeds for order in orders}
        if any(key not in keys or not set(run).issubset(args.modes)
               for key, run in previous["runs"].items()):
            parser.error("resume would omit existing results, keep all seeds, modes and orders")
    torch.set_num_threads(1)
    configure_determinism(True)
    if args.study:
        report = study(args)
        print(json.dumps(report["means"], indent=2))
    else:
        results = {str(s): run_seed(args.out / f"seed{s}", s, args) for s in args.seeds}
        report = dict(validation_seed=VALIDATION_SEED, test_seed=TEST_SEED, runs=results)
    report.update(python=platform.python_version(), torch=str(torch.__version__))
    tmp = args.out / "results.json.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.out / "results.json")


if __name__ == "__main__":
    main()

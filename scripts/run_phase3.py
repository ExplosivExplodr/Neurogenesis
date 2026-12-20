#!/usr/bin/env python3
"""Phase 3 reference benchmark driver (continual learning).

Runs on the CPU reference environment:
  - fast weights (Phase 3): synthetic associative recall, matched budget vs the
    baseline; TinyStories full-training comparison against the Phase 1 anchors;
    frozen-anchor fast-weight-only training (identity-preserving communication);
  - slow-weight consolidation: plain, EWC, L2-SP, replay and the two combined
    methods over sequential paired-associate sessions, 3 seeds each;
  - a lambda dose-response sweep for EWC and L2-SP;
  - a 4-session variant to check the ordering does not depend on the 3-session setup;
  - verification: signal verification (wrong claims rejected), replay of
    interrupted consolidation is not applicable (sessions are atomic), bitwise
    repeatability of fast-weight and continual runs, saved-checkpoint re-evaluation
    and unit tests.

Stages are cached as results/phase3/summaries/<name>.json; run directories live
under results/phase3/runs/<name>/. Re-running after an interruption reuses finished
stages (use --force to redo everything).

Usage:
    python scripts/run_phase3.py [--out results/phase3] [--seeds 0,1,2] [--force]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from neurogenesis import __version__  # noqa: E402
from neurogenesis.checkpoint import load_checkpoint, load_into_model, read_meta, save_checkpoint  # noqa: E402
from neurogenesis.config import Config, apply_overrides, load_config  # noqa: E402
from neurogenesis.consolidation import ContinualTrainer, consolidate_sessions, verify_signals  # noqa: E402
from neurogenesis.data.prepare import prepare_tinystories  # noqa: E402
from neurogenesis.data.sessions import make_sessions  # noqa: E402
from neurogenesis.learning_eval import evaluate_sessions  # noqa: E402
from neurogenesis.train import build_model, parameter_report, train  # noqa: E402

CPU = torch.device("cpu")
METHODS = ("plain", "ewc", "l2sp", "replay", "ewc_replay", "l2sp_replay")
DOSE_EWC = (0.1, 1.0, 10.0)
DOSE_L2SP = (0.01, 0.1, 1.0)


def log(msg: str) -> None:
    print(f"[bench3] {msg}", flush=True)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def cached(out: Path, name: str, fn, force: bool):
    """Run fn() unless a cached summary exists for this stage."""
    path = out / "summaries" / f"{name}.json"
    if path.is_file() and not force:
        log(f"reuse {name}")
        return json.loads(path.read_text())
    log(f"run {name}")
    t0 = time.perf_counter()
    res = fn()
    res["wall_time_s"] = round(time.perf_counter() - t0, 2)
    _write_json(path, res)
    log(f"done {name} in {res['wall_time_s']}s")
    return res


def fresh_train(cfg: Config, run_dir: Path, **kwargs) -> dict:
    if run_dir.exists():
        shutil.rmtree(run_dir)
    kwargs.pop("log", None)
    return train(cfg, run_dir, log=log, **kwargs)


def compare_checkpoints(a_path: Path, b_path: Path) -> dict:
    a = load_checkpoint(a_path)
    b = load_checkpoint(b_path)
    sa, sb = a["state_dict"], b["state_dict"]
    same_keys = set(sa) == set(sb)
    bitwise = same_keys and all(torch.equal(sa[k], sb[k]) for k in sa)
    max_diff = 0.0
    if same_keys:
        for k in sa:
            if not torch.equal(sa[k], sb[k]):
                max_diff = max(max_diff, float((sa[k].float() - sb[k].float()).abs().max()))
    return {
        "same_keys": same_keys,
        "weights_bitwise_equal": bool(bitwise),
        "max_abs_weight_diff": max_diff,
        "step_a": a["meta"]["step"],
        "step_b": b["meta"]["step"],
        "metrics_equal": a["meta"].get("metrics") == b["meta"].get("metrics"),
    }


def compact(summary: dict) -> dict:
    keep = (
        "run_dir",
        "kind",
        "trainable",
        "device",
        "params",
        "data_fingerprint",
        "steps_completed",
        "planned_steps",
        "tokens_seen",
        "best",
        "last_eval",
        "cortex_intact",
        "checkpoint",
        "init_from",
        "fast_weight_stats",
        "wall_time_s",
    )
    return {k: summary.get(k) for k in keep}


def run_consolidation(cfg: Config, out: Path, name: str, *, method: str | None = None, save_ckpt: bool = True) -> dict:
    """Run one continual session loop in-process and save a compact result + final checkpoint."""
    t0 = time.perf_counter()
    torch.manual_seed(int(cfg.train.seed))
    model = build_model(cfg)
    trainer = ContinualTrainer(cfg, model, device=CPU, log=lambda *a, **k: None)
    result = trainer.run(method=method, log=lambda *a, **k: None)
    final = [evaluate_sessions(model, result.sessions, CPU)]
    run_dir = out / "runs" / name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "checkpoints" / "last"
    checkpoint = None
    if save_ckpt:
        meta = save_checkpoint(
            ckpt_dir,
            model=model,
            config=cfg,
            kind="consolidated",
            step=int(cfg.data.continual_sessions),
            tokens_seen=0,
            trainable="all",
            data_fingerprint=None,
            metrics={"continual": result.metrics},
            extra={"method": result.method},
            include_rng=False,
        )
        checkpoint = str(ckpt_dir)
    payload = {
        "name": name,
        "method": result.method,
        "seed": int(cfg.train.seed),
        "history": result.history,
        "pre_accuracies": result.pre_accuracies,
        "metrics": result.metrics,
        "session_results": result.session_results,
        "params": parameter_report(model),
        "sessions": [s.to_dict() for s in result.sessions],
        "final_eval_from_checkpoint_model": final,
        "checkpoint": checkpoint,
        "run_dir": str(run_dir),
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }
    _write_json(run_dir / "summary.json", payload)
    return payload


def anchor_for(seed: int, data_fp: str, cfg_tiny: Config, out: Path, anchors_mode: str, force: bool) -> dict:
    p1 = ROOT / "results" / "phase1" / "runs" / f"tiny_baseline_seed{seed}" / "checkpoints" / "last"
    if anchors_mode in ("auto", "phase1") and p1.is_dir():
        try:
            meta = read_meta(p1)
            if (
                meta.get("kind") == "baseline"
                and meta.get("data_fingerprint") == data_fp
                and meta["config"]["model"] == cfg_tiny.to_dict()["model"]
                and int(meta["step"]) == cfg_tiny.train.steps
            ):
                return {"seed": seed, "path": str(p1), "source": "phase1", "step": int(meta["step"]),
                        "val_bpb": meta["metrics"]["val"]["bpb"], "val_loss": meta["metrics"]["val"]["loss"]}
        except (OSError, ValueError, KeyError):
            pass
    if anchors_mode == "phase1":
        raise RuntimeError(f"Phase 1 anchor for seed {seed} not found at {p1}")
    name = f"anchor_tiny_seed{seed}"
    cfg = apply_overrides(cfg_tiny, [f"train.seed={seed}", "train.device=cpu"])
    summary = cached(out, name, lambda cfg=cfg, name=name: fresh_train(cfg, out / "runs" / name), force)
    v = summary["last_eval"]["val"]
    return {"seed": seed, "path": str(out / "runs" / name / "checkpoints" / "last"), "source": "phase3",
            "step": summary["steps_completed"], "val_bpb": v["bpb"], "val_loss": v["loss"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "phase3"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--anchors", default="auto", choices=("auto", "phase1", "retrain"))
    ap.add_argument("--skip-lm-frozen", action="store_true", help="skip the slow frozen-anchor LM fast-weight runs")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]

    cfg_tiny = load_config(ROOT / "configs" / "tiny.yaml")
    cfg_fw_lm = load_config(ROOT / "configs" / "tiny_fastweights.yaml")
    cfg_synth_base = load_config(ROOT / "configs" / "synthetic_baseline.yaml")
    cfg_synth_fw = load_config(ROOT / "configs" / "synthetic_fastweights.yaml")
    cfg_cont = load_config(ROOT / "configs" / "continual.yaml")

    data_meta = prepare_tinystories(cfg_tiny, log=log)
    data_fp = data_meta["fingerprint"]
    log(f"data fingerprint {data_fp[:12]} revision {data_meta['revision'][:12]}")

    anchors = {}
    for s in seeds:
        anchors[str(s)] = anchor_for(s, data_fp, cfg_tiny, out, args.anchors, args.force)
        log(f"anchor seed {s}: {anchors[str(s)]['source']} step {anchors[str(s)]['step']} bpb {anchors[str(s)]['val_bpb']:.4f}")

    # -- A. fast weights on synthetic associative recall (matched 3000 steps, the Phase 1 budget) ----
    syn_ov = [
        "train.steps=3000",
        "train.warmup_steps=150",
        "train.min_lr_ratio=0.03",
        "train.eval_every=3000",
        "train.log_every=3000",
        "train.save_every=3000",
    ]
    synth_runs: dict[str, dict[str, dict]] = {"baseline": {}, "fast_weights": {}}
    for s in seeds:
        for label, base_cfg in (("baseline", cfg_synth_base), ("fast_weights", cfg_synth_fw)):
            name = f"synth_{label}_matched_seed{s}"
            cfg = apply_overrides(base_cfg, syn_ov + [f"train.seed={s}", "train.device=cpu"])
            run_dir = out / "runs" / name
            synth_runs[label][str(s)] = cached(
                out, name, lambda cfg=cfg, run_dir=run_dir: fresh_train(cfg, run_dir), args.force
            )

    # -- B. fast weights on TinyStories: full matched training -------------------
    lm_matched: dict[str, dict] = {}
    for s in seeds:
        name = f"lm_fw_matched_seed{s}"
        cfg = apply_overrides(cfg_fw_lm, [f"train.seed={s}", "train.device=cpu"])
        run_dir = out / "runs" / name
        lm_matched[str(s)] = cached(
            out, name, lambda cfg=cfg, run_dir=run_dir: fresh_train(cfg, run_dir), args.force
        )

    # -- C. fast weights on frozen Phase 1 anchors (train.mode=fast) -------------
    lm_frozen: dict[str, dict] = {}
    if not args.skip_lm_frozen:
        for s in seeds:
            name = f"lm_fw_frozen_seed{s}"
            anchor = Path(anchors[str(s)]["path"])
            cfg = apply_overrides(
                cfg_fw_lm,
                [
                    f"train.seed={s}",
                    "train.device=cpu",
                    "train.mode=fast",
                    "train.steps=350",
                    "train.warmup_steps=20",
                    "train.weight_decay=0.0",
                    "train.eval_every=50",
                    "train.log_every=50",
                    "train.save_every=350",
                ],
            )
            run_dir = out / "runs" / name
            lm_frozen[str(s)] = cached(
                out,
                name,
                lambda cfg=cfg, run_dir=run_dir, anchor=anchor: fresh_train(cfg, run_dir, init_from=anchor),
                args.force,
            )

    # -- D. continual consolidation: 6 methods x seeds ---------------------------
    continual: dict[str, dict[str, dict]] = {m: {} for m in METHODS}
    for m in METHODS:
        for s in seeds:
            name = f"continual_{m}_seed{s}"
            cfg = apply_overrides(cfg_cont, [f"continual.method={m}", f"train.seed={s}"])
            continual[m][str(s)] = cached(
                out, name, lambda cfg=cfg, name=name, m=m: run_consolidation(cfg, out, name, method=m), args.force
            )

    # -- E. dose-response sweeps -------------------------------------------------
    def dose_sweep() -> dict:
        res: dict[str, dict[str, dict]] = {"ewc": {}, "l2sp": {}}
        for method, field, values in (("ewc", "ewc_lambda", DOSE_EWC), ("l2sp", "l2sp_lambda", DOSE_L2SP)):
            for lam in values:
                key = f"{lam:g}"
                res[method][key] = {}
                for s in seeds:
                    cfg = apply_overrides(
                        cfg_cont,
                        [f"continual.method={method}", f"continual.{field}={lam}", f"train.seed={s}"],
                    )
                    name = f"dose_{method}_{key}_seed{s}"
                    run = run_consolidation(cfg, out, name, method=method, save_ckpt=False)
                    res[method][key][str(s)] = {
                        "metrics": run["metrics"],
                        "wall_time_s": run["wall_time_s"],
                    }
        return res

    dose_res = cached(out, "dose_response", dose_sweep, args.force)

    # -- F. 4-session variant ----------------------------------------------------
    longer: dict[str, dict[str, dict]] = {m: {} for m in METHODS}
    for m in METHODS:
        for s in seeds:
            cfg = apply_overrides(
                cfg_cont,
                [
                    "data.continual_sessions=4",
                    "data.continual_pairs=6",
                    "data.continual_keys=24",
                    f"continual.method={m}",
                    f"train.seed={s}",
                ],
            )
            name = f"continual4_{m}_seed{s}"
            longer[m][str(s)] = cached(
                out,
                name,
                lambda cfg=cfg, name=name, m=m: run_consolidation(cfg, out, name, method=m, save_ckpt=False),
                args.force,
            )

    # -- G. verification ---------------------------------------------------------
    def verify_fast_weights_determinism() -> dict:
        overrides = [
            "train.seed=0",
            "train.device=cpu",
            "train.steps=200",
            "train.warmup_steps=20",
            "train.eval_every=200",
            "train.log_every=300",
            "train.save_every=200",
        ]
        cfg = apply_overrides(cfg_synth_fw, overrides)
        a_dir = out / "verify" / "fw_repeat_a"
        b_dir = out / "verify" / "fw_repeat_b"
        sa = fresh_train(cfg, a_dir, log=log)
        sb = fresh_train(cfg, b_dir, log=log)
        cmp = compare_checkpoints(a_dir / "checkpoints" / "last", b_dir / "checkpoints" / "last")
        return {
            "overrides": overrides,
            "summary": compact(sa),
            "comparison": cmp,
            "val_accuracy_a": sa["last_eval"]["synthetic_eval"]["accuracy"],
            "val_accuracy_b": sb["last_eval"]["synthetic_eval"]["accuracy"],
        }

    verify_fw = cached(out, "verify_fast_weights_determinism", verify_fast_weights_determinism, args.force)

    def verify_continual_determinism() -> dict:
        from neurogenesis.checkpoint import state_dict_digest

        res = {}
        for method in ("plain", "ewc"):
            cfg = apply_overrides(cfg_cont, [f"continual.method={method}", "train.seed=0"])
            runs = []
            for rep in ("a", "b"):
                torch.manual_seed(0)
                model = build_model(cfg)
                trainer = ContinualTrainer(cfg, model, device=CPU, log=lambda *a, **k: None)
                result = trainer.run(method=method, log=lambda *a, **k: None)
                runs.append((result, state_dict_digest(model)))
            a, b = runs
            res[method] = {
                "history_a": a[0].history,
                "history_b": b[0].history,
                "histories_equal": a[0].history == b[0].history,
                "weights_bitwise_equal": a[1] == b[1],
                "final_accuracies": a[0].metrics["final_accuracies"],
            }
        return res

    verify_cont = cached(out, "verify_continual_determinism", verify_continual_determinism, args.force)

    def verify_signal_verification() -> dict:
        cfg = apply_overrides(cfg_cont, ["continual.method=plain", "train.seed=0"])
        sessions = make_sessions(cfg.data)
        # Corrupt one claimed value in session 1 with a different value token.
        s1 = sessions[1]
        key, true_value = s1.pairs[0]
        marker = sessions[0].marker  # value tokens live in [marker - continual_values, marker)
        wrong_value = true_value + 1 if true_value + 1 < marker else true_value - 1
        wrong_signal = (key, wrong_value)
        # The candidate signal list for session 1 is: every true pair, plus one
        # conflicting false claim (key -> wrong_value) for the first pair's key.
        signals = [list(s.pairs) for s in sessions]
        signals[1] = list(s1.pairs) + [wrong_signal]
        accepted, rejected = verify_signals(s1, signals[1])

        def run_case(verify: bool) -> dict:
            # Run sessions 0 and 1 only, so the model is inspected right after session 1's
            # own consolidation (session 2 would otherwise overwrite it under `plain`).
            c = apply_overrides(cfg, [f"continual.verify_signals={'true' if verify else 'false'}"])
            torch.manual_seed(0)
            model = build_model(c)
            trainer = ContinualTrainer(c, model, device=CPU, log=lambda *a, **k: None)
            trainer.sessions = trainer.sessions[:2]
            result = trainer.run(
                signals_per_session=[list(x) for x in signals[:2]], log=lambda *a, **k: None
            )
            # what does the model predict for the corrupted query straight after session 1?
            x, y = s1.query_batch()
            with torch.no_grad():
                logits = model(x)
                if isinstance(logits, tuple):
                    logits = logits[0]
                preds = logits[:, -1, :].float().argmax(dim=-1)
            return {
                "history": result.history,
                "metrics": result.metrics,
                "session_results": result.session_results,
                "predicted_value_for_corrupted_key": int(preds[0].item()),
                "corrupted_query_key": key,
                "true_value": true_value,
                "wrong_claim": wrong_value,
                "predicted_true": int(preds[0].item()) == true_value,
                "predicted_wrong": int(preds[0].item()) == wrong_value,
                "session_accuracy": float((preds == y).float().mean().item()),
                "predicted_values": [int(v) for v in preds.tolist()],
            }

        return {
            "corrupted_session": 1,
            "corrupted_key": key,
            "true_value": true_value,
            "wrong_claim": wrong_value,
            "signals_received": len(signals[1]),
            "accepted": accepted,
            "rejected": rejected,
            "accepted_count": len(accepted),
            "rejected_count": len(rejected),
            "with_verification": run_case(True),
            "without_verification": run_case(False),
        }

    verify_sig = cached(out, "verify_signals", verify_signal_verification, args.force)

    def verify_cli_reload() -> dict:
        ckpt = out / "runs" / "continual_ewc_seed0" / "checkpoints" / "last"
        cmd = [
            sys.executable, "-m", "neurogenesis", "eval",
            "--config", str(ROOT / "configs" / "continual.yaml"),
            "--checkpoint", str(ckpt),
            "--set", "continual.method=ewc",
        ]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"fresh-process continual eval failed:\n{proc.stderr[-3000:]}")
        payload = json.loads(proc.stdout[proc.stdout.index("{") :])
        saved = json.loads((out / "runs" / "continual_ewc_seed0" / "summary.json").read_text())
        cmd_vals = [s["accuracy"] for s in payload["metrics"]["sessions"]]
        expected = saved["metrics"]["final_accuracies"]
        return {
            "command": " ".join(cmd),
            "checkpoint": str(ckpt),
            "reloaded_accuracies": cmd_vals,
            "expected_accuracies": expected,
            "exact": cmd_vals == expected,
        }

    verify_reload = cached(out, "verify_cli_reload", verify_cli_reload, args.force)

    def verify_unit_tests() -> dict:
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
            cwd=ROOT, capture_output=True, text=True,
        )
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-4:]
        return {"command": "python3 -m unittest discover -s tests", "returncode": proc.returncode, "tail": tail}

    verify_tests = cached(out, "verify_unit_tests", verify_unit_tests, args.force)

    # -- aggregate ---------------------------------------------------------------
    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "package_version": __version__,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "torch": torch.__version__,
            "mps_available": bool(torch.backends.mps.is_available()),
            "reference_device": "cpu",
        },
        "seeds": seeds,
        "data": data_meta,
        "anchors": anchors,
        "fast_weights": {
            "synthetic_matched": {
                label: {s: compact(v) for s, v in runs.items()} for label, runs in synth_runs.items()
            },
            "lm_matched": {s: compact(v) for s, v in lm_matched.items()},
            "lm_frozen": {s: compact(v) for s, v in lm_frozen.items()},
        },
        "continual": {
            m: {s: {k: v[k] for k in ("method", "seed", "history", "pre_accuracies", "metrics", "session_results", "params", "wall_time_s", "checkpoint")}
                for s, v in runs.items()}
            for m, runs in continual.items()
        },
        "dose_response": dose_res,
        "continual_4_sessions": {
            m: {s: {k: v[k] for k in ("method", "seed", "history", "metrics", "wall_time_s")} for s, v in runs.items()}
            for m, runs in longer.items()
        },
        "verification": {
            "fast_weights_repeat": verify_fw,
            "continual_repeat": verify_cont,
            "signal_verification": verify_sig,
            "cli_reload": verify_reload,
            "unit_tests": verify_tests,
        },
    }
    _write_json(out / "results.json", results)
    log(f"wrote {out / 'results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Phase 4 reference benchmark driver (structural plasticity).

Runs on the CPU reference environment:
  - TinyStories structural growth on the frozen Phase 1 anchors (3 seeds):
    hippocampus-ranked proposals -> identity-preserving insertion -> new-module-only
    training -> validation gate -> accept (save) or reject (rollback);
  - a module-type showcase on seed 0 (transformer layer vs adapter vs memory layer
    at the proposer's top-depth boundary, same budget);
  - a strict-gate control: the same top candidate that is normally accepted is
    rejected and rolled back when the improvement threshold is raised;
  - synthetic associative-recall growth attempts (3 seeds): validation rejects
    growth that does not measurably improve the task and rolls it back;
  - verification: insertion identity for every module type, deterministic
    pipeline repetition (accepted-growth path), fresh-process reload of an
    accepted expanded checkpoint, and unit tests.

Expensive stages are cached as results/phase4/summaries/<name>.json; run
directories live under results/phase4/runs/<name>/. Re-run after interruption
reuses finished stages (use --force to redo).

Usage:
    python scripts/run_phase4.py [--out results/phase4] [--seeds 0,1,2] [--force]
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
from neurogenesis.checkpoint import load_checkpoint, read_meta, state_dict_digest  # noqa: E402
from neurogenesis.config import apply_overrides, load_config  # noqa: E402
from neurogenesis.data.lm import load_prepared, sample_lm_batch  # noqa: E402
from neurogenesis.data.prepare import prepare_tinystories  # noqa: E402
from neurogenesis.model import ExpandableLM, TransformerLM, make_structural_module  # noqa: E402
from neurogenesis.seeding import set_seed  # noqa: E402
from neurogenesis.proposer import HippocampalProposer, Proposal  # noqa: E402
from neurogenesis.structural import (  # noqa: E402
    ArchitectureManager,
    evaluate_model,
    load_expanded_checkpoint,
)
from neurogenesis.train import build_model  # noqa: E402

CPU = torch.device("cpu")
SHOWCASE_DEPTH = -1  # top-demand boundary for the TinyStories anchor (boundary update magnitude)


def log(msg: str) -> None:
    print(f"[bench4] {msg}", flush=True)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def cached(out: Path, name: str, fn, force: bool):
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


def _compact_record(r) -> dict:
    return {
        "attempt": r.attempt,
        "round_index": r.round_index,
        "proposal": r.proposal,
        "module_id": r.module_id,
        "params_new": r.params_new,
        "identity_preserved": r.identity_preserved,
        "score_before": r.score_before,
        "score_after": r.score_after,
        "direction": r.direction,
        "relative_improvement": r.relative_improvement,
        "accepted": r.accepted,
        "rolled_back": r.rolled_back,
        "rolled_back_digest_equal": r.rolled_back_digest_equal,
        "cortex_intact": r.cortex_intact,
        "trained_steps": r.trained_steps,
        "train_loss_first": r.train_loss_first,
        "train_loss_last": r.train_loss_last,
        "reason": r.reason,
        "elapsed_s": r.elapsed_s,
        "architecture": r.architecture,
        "checkpoint": r.checkpoint,
    }


def _build_expandable(cfg, anchor_sd: dict) -> ExpandableLM:
    model = ExpandableLM(cfg.model, cfg.structural)
    model.load_cortex_state_dict({k: v.clone() for k, v in anchor_sd.items()})
    return model


def anchor_for(seed: int, data_fp: str, cfg_tiny, out: Path, anchors_mode: str, force: bool) -> dict:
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
                return {
                    "seed": seed, "path": str(p1), "source": "phase1", "step": int(meta["step"]),
                    "val_bpb": meta["metrics"]["val"]["bpb"], "val_loss": meta["metrics"]["val"]["loss"],
                }
        except (OSError, ValueError, KeyError):
            pass
    if anchors_mode == "phase1":
        raise RuntimeError(f"Phase 1 anchor for seed {seed} not found at {p1}")
    name = f"anchor_tiny_seed{seed}"
    run_dir = out / "runs" / name
    cfg = apply_overrides(cfg_tiny, [f"train.seed={seed}", "train.device=cpu"])

    def _train():
        if run_dir.exists():
            shutil.rmtree(run_dir)
        from neurogenesis.train import train

        summary = train(cfg, run_dir, log=log)
        return {k: summary[k] for k in ("steps_completed", "tokens_seen")}

    cached(out, name, _train, force)
    meta = read_meta(run_dir / "checkpoints" / "last")
    return {
        "seed": seed, "path": str(run_dir / "checkpoints" / "last"), "source": "phase4",
        "step": int(meta["step"]), "val_bpb": meta["metrics"]["val"]["bpb"],
        "val_loss": meta["metrics"]["val"]["loss"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "phase4"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--anchors", default="auto", choices=("auto", "phase1", "retrain"))
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]

    cfg_tiny = load_config(ROOT / "configs" / "tiny.yaml")
    cfg_struct_tiny = load_config(ROOT / "configs" / "structure_tiny.yaml")
    cfg_struct_synth = load_config(ROOT / "configs" / "structure_synthetic.yaml")

    data_meta = prepare_tinystories(cfg_tiny, log=log)
    data_fp = data_meta["fingerprint"]
    log(f"data fingerprint {data_fp[:12]} revision {data_meta['revision'][:12]}")

    anchors: dict[str, dict] = {}
    anchor_sd: dict[str, dict] = {}
    for s in seeds:
        anchors[str(s)] = anchor_for(s, data_fp, cfg_tiny, out, args.anchors, args.force)
        payload = load_checkpoint(anchors[str(s)]["path"])
        anchor_sd[str(s)] = payload["state_dict"]
        log(f"anchor seed {s}: {anchors[str(s)]['source']} step {anchors[str(s)]['step']} bpb {anchors[str(s)]['val_bpb']:.4f}")

    # -- A. TinyStories structural growth per seed ---------------------------
    st_growth: dict[str, dict] = {}

    def run_tiny_growth(seed: int) -> dict:
        cfg = apply_overrides(cfg_struct_tiny, [f"structural.seed={seed}", "structural.max_rounds=2"])
        model = _build_expandable(cfg, anchor_sd[str(seed)])
        mgr = ArchitectureManager(model, cfg, device=CPU, log=log)
        run_dir = out / "runs" / f"structure_tiny_seed{seed}"
        mgr.set_checkpoint_dir(run_dir / "checkpoints")
        started = time.perf_counter()
        records = mgr.run()
        summary = mgr.summary()
        final_eval = evaluate_model(mgr.model, cfg, mgr.data, CPU)
        payload = {
            "seed": seed,
            "name": f"structure_tiny_seed{seed}",
            "anchor_bpb": anchors[str(seed)]["val_bpb"],
            "anchor_checkpoint": anchors[str(seed)]["path"],
            "config": cfg.to_dict(),
            "history": [_compact_record(r) for r in records],
            "final": {
                "architecture": mgr.current_architecture(),
                "extra": mgr.model.extra_stats(),
                "params_total": summary["params_total"],
                "accepted": summary["accepted"],
                "attempts": summary["attempts"],
                "bpb": final_eval["score"],
                "raw": final_eval["raw"],
            },
            "proposer": summary["proposer"],
            "run_dir": str(run_dir),
            "wall_time_s": round(time.perf_counter() - started, 2),
        }
        _write_json(run_dir / "summary.json", payload)
        return payload

    for s in seeds:
        st_growth[str(s)] = cached(out, f"structure_tiny_seed{s}", lambda s=s: run_tiny_growth(s), args.force)

    # -- B. module-type showcase on seed 0 ------------------------------------
    def run_showcase() -> dict:
        res: dict[str, dict] = {}
        for kind in ("transformer_layer", "adapter", "memory_layer"):
            cfg = apply_overrides(
                cfg_struct_tiny,
                [
                    "structural.seed=0",
                    "structural.max_rounds=1",
                    "structural.max_extra_modules=1",
                    "structural.max_layer_increase=1",
                ],
            )
            model = _build_expandable(cfg, anchor_sd["0"])
            mgr = ArchitectureManager(model, cfg, device=CPU, log=log)
            run_dir = out / "runs" / f"type_showcase_{kind}_seed0"
            mgr.set_checkpoint_dir(run_dir / "checkpoints")
            proposal = Proposal(
                module_type=kind,
                after_base_depth=SHOWCASE_DEPTH,
                score=1.0,
                demand=1.0,
                rationale={"source": "showcase", "after_base_depth": SHOWCASE_DEPTH},
            )
            rec = mgr.validate_proposal(proposal, attempt=1, round_index=0)
            payload = {
                "kind": kind,
                "seed": 0,
                "after_base_depth": SHOWCASE_DEPTH,
                "record": _compact_record(rec),
                "final_architecture": mgr.current_architecture(),
                "final_extra": mgr.model.extra_stats(),
                "anchor_bpb": anchors["0"]["val_bpb"],
                "run_dir": str(run_dir),
            }
            _write_json(run_dir / "summary.json", payload)
            res[kind] = payload
        return res

    showcase = cached(out, "type_showcase_seed0", run_showcase, args.force)

    # -- C. strict-gate rejection + rollback control (seed 0) -----------------
    def run_rejection_control() -> dict:
        cfg = apply_overrides(
            cfg_struct_tiny,
            [
                "structural.seed=0",
                "structural.max_rounds=1",
                "structural.max_extra_modules=1",
                "structural.max_layer_increase=1",
                "structural.min_relative_improvement=0.5",
            ],
        )
        model = _build_expandable(cfg, anchor_sd["0"])
        mgr = ArchitectureManager(model, cfg, device=CPU, log=log)
        run_dir = out / "runs" / "rejection_control_seed0"
        mgr.set_checkpoint_dir(run_dir / "checkpoints")
        digest_before = state_dict_digest(mgr.model)
        arch_before = mgr.current_architecture()
        score_before = evaluate_model(mgr.model, cfg, mgr.data, CPU)["score"]
        proposal = Proposal(
            module_type="transformer_layer",
            after_base_depth=SHOWCASE_DEPTH,
            score=1.0,
            demand=1.0,
            rationale={"source": "rejection_control", "after_base_depth": SHOWCASE_DEPTH},
        )
        rec = mgr.validate_proposal(proposal, attempt=1, round_index=0)
        payload = {
            "seed": 0,
            "threshold": 0.5,
            "proposal": proposal.to_dict(),
            "record": _compact_record(rec),
            "digest_equal_after_rollback": bool(state_dict_digest(mgr.model) == digest_before),
            "architecture_restored": bool(mgr.current_architecture() == arch_before),
            "architecture": mgr.current_architecture(),
            "params_after": int(sum(p.numel() for p in mgr.model.parameters())),
            "score_before": score_before,
            "run_dir": str(run_dir),
        }
        _write_json(run_dir / "summary.json", payload)
        return payload

    rejection = cached(out, "rejection_control_seed0", run_rejection_control, args.force)

    # -- D. synthetic recall growth attempts (cheap, 3 seeds) -----------------
    synth_runs: dict[str, dict] = {}

    def run_synth_growth(seed: int) -> dict:
        anchor_path = ROOT / "results" / "phase3" / "runs" / f"synth_baseline_matched_seed{seed}" / "checkpoints" / "last"
        if not anchor_path.is_dir():
            raise RuntimeError(f"synthetic anchor not found at {anchor_path}; run Phase 3 first")
        anchor_payload = load_checkpoint(anchor_path)
        cfg = apply_overrides(cfg_struct_synth, [f"structural.seed={seed}", "structural.max_rounds=2"])
        model = _build_expandable(cfg, anchor_payload["state_dict"])
        mgr = ArchitectureManager(model, cfg, device=CPU, log=log)
        run_dir = out / "runs" / f"structure_synth_seed{seed}"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        mgr.set_checkpoint_dir(run_dir / "checkpoints")
        started = time.perf_counter()
        records = mgr.run()
        final_eval = evaluate_model(mgr.model, cfg, None, CPU)
        payload = {
            "seed": seed,
            "anchor_checkpoint": str(anchor_path),
            "history": [_compact_record(r) for r in records],
            "final": {
                "architecture": mgr.current_architecture(),
                "extra": mgr.model.extra_stats(),
                "accepted": mgr.summary()["accepted"],
                "attempts": mgr.summary()["attempts"],
                "accuracy": final_eval["score"],
                "raw": final_eval["raw"],
            },
            "run_dir": str(run_dir),
            "wall_time_s": round(time.perf_counter() - started, 2),
        }
        _write_json(run_dir / "summary.json", payload)
        return payload

    for s in seeds:
        synth_runs[str(s)] = cached(out, f"structure_synth_seed{s}", lambda s=s: run_synth_growth(s), args.force)

    # -- E. verification --------------------------------------------------------
    def verify_identity() -> dict:
        cfg = cfg_struct_tiny
        model = _build_expandable(cfg, anchor_sd["0"]).to(CPU).eval()
        data = load_prepared(cfg, verify=False)
        idx, _ = sample_lm_batch(data.train_tokens, 4, 64, 0, 123456)
        idx = idx.to(CPU)
        with torch.no_grad():
            before = model(idx).detach().clone()
        out = {}
        for kind in ("transformer_layer", "adapter", "memory_layer"):
            module = make_structural_module(kind, cfg.model, cfg.structural)
            mid = model.next_module_id()
            model.insert_module(mid, kind, module, SHOWCASE_DEPTH)
            with torch.no_grad():
                after = model(idx).detach().clone()
            out[kind] = {
                "params": int(sum(p.numel() for p in module.parameters())),
                "max_abs_logit_diff": float((after - before).abs().max().item()),
                "exact_equal": bool(torch.equal(after, before)),
            }
            model.remove_module(mid)
        return out

    verify_identity_res = cached(out, "verify_identity", verify_identity, args.force)

    def verify_pipeline_repeat() -> dict:
        # Two fresh runs of the accepted-growth pipeline on the synthetic anchor with the
        # same deterministic accept evaluator (score = 1 + number of extra modules) and real
        # candidate training. Compares architecture, weights and saved checkpoint metrics.
        anchor_payload = load_checkpoint(ROOT / "results" / "phase3" / "runs" / "synth_baseline_matched_seed0" / "checkpoints" / "last")
        cfg = apply_overrides(
            cfg_struct_synth,
            [
                "structural.seed=0",
                "structural.max_rounds=1",
                "structural.max_extra_modules=1",
                "structural.max_layer_increase=0",
                "structural.train_steps=200",
                "structural.warmup_steps=20",
                "structural.min_relative_improvement=0.25",
            ],
        )
        repeats = []
        for rep in ("a", "b"):
            set_seed(0)  # identical RNG starting point for each fresh run (proposer + module init)
            model = _build_expandable(cfg, anchor_payload["state_dict"])
            mgr = ArchitectureManager(
                model,
                cfg,
                device=CPU,
                log=lambda *a, **k: None,
                evaluate_fn=lambda m: {"score": 1.0 + len(m.extra), "direction": "higher", "raw": {"n": len(m.extra)}},
            )
            run_dir = out / "verify" / f"pipeline_repeat_{rep}"
            if run_dir.exists():
                shutil.rmtree(run_dir)
            mgr.set_checkpoint_dir(run_dir / "checkpoints")
            records = mgr.run(max_rounds=1, max_attempts=1)
            digest = state_dict_digest(mgr.model)
            repeats.append({"record": _compact_record(records[0]), "digest": digest, "arch": mgr.current_architecture()})
        a, b = repeats
        return {
            "accepted_a": a["record"]["accepted"],
            "accepted_b": b["record"]["accepted"],
            "architectures_equal": a["arch"] == b["arch"],
            "weights_bitwise_equal": a["digest"] == b["digest"],
            "relative_improvement_a": a["record"]["relative_improvement"],
            "relative_improvement_b": b["record"]["relative_improvement"],
            "architecture": a["arch"],
        }

    verify_repeat_res = cached(out, "verify_pipeline_repeat", verify_pipeline_repeat, args.force)

    def verify_checkpoint_fresh_process() -> dict:
        ckpt = showcase["transformer_layer"]["record"]["checkpoint"]
        if not ckpt:
            return {"exact": False, "error": "showcase transformer_layer checkpoint missing"}
        code = (
            "import json, sys, torch\n"
            "from neurogenesis.config import Config\n"
            "from neurogenesis.data.lm import load_prepared\n"
            "from neurogenesis.structural import load_expanded_checkpoint, evaluate_model\n"
            "model, meta = load_expanded_checkpoint(sys.argv[1])\n"
            "cfg = Config.from_dict(meta['config'])\n"
            "data = load_prepared(cfg, verify=False)\n"
            "val = evaluate_model(model, cfg, data, torch.device('cpu'))\n"
            "print(json.dumps({'bpb': val['score'], 'architecture': model.architecture(), 'step': meta['step']}))\n"
        )
        proc = subprocess.run([sys.executable, "-c", code, ckpt], cwd=ROOT, capture_output=True, text=True)
        if proc.returncode != 0:
            return {"exact": False, "error": proc.stderr[-2000:], "checkpoint": ckpt}
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        expected_bpb = showcase["transformer_layer"]["record"]["score_after"]
        expected_arch = showcase["transformer_layer"]["final_architecture"]
        return {
            "checkpoint": ckpt,
            "reloaded_bpb": payload["bpb"],
            "expected_bpb": expected_bpb,
            "bpb_abs_diff": abs(payload["bpb"] - expected_bpb),
            "architecture_equal": payload["architecture"] == expected_arch,
            "exact": bool(payload["bpb"] == expected_bpb and payload["architecture"] == expected_arch),
        }

    verify_reload_res = cached(out, "verify_checkpoint_fresh_process", verify_checkpoint_fresh_process, args.force)

    def verify_unit_tests() -> dict:
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
            cwd=ROOT, capture_output=True, text=True,
        )
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-4:]
        return {"command": "python3 -m unittest discover -s tests", "returncode": proc.returncode, "tail": tail}

    verify_tests = cached(out, "verify_unit_tests", verify_unit_tests, args.force)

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
        "tinystories_growth": st_growth,
        "type_showcase": showcase,
        "rejection_control": rejection,
        "synthetic_growth": synth_runs,
        "verification": {
            "identity_all_types": verify_identity_res,
            "pipeline_repeat": verify_repeat_res,
            "checkpoint_fresh_process": verify_reload_res,
            "unit_tests": verify_tests,
        },
    }
    _write_json(out / "results.json", results)
    log(f"wrote {out / 'results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

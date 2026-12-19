#!/usr/bin/env python3
"""Phase 1 reference benchmark driver.

Runs (on the CPU reference environment):
  - size / throughput probes (CPU and MPS, baseline and memory-enabled),
  - TinyStories baseline cortex training, 3 seeds,
  - identity-preserving memory training on top of each frozen anchor, 3 seeds,
  - synthetic associative-recall baseline and memory runs, 3 seeds,
  - verification: bitwise repeatability, interrupted+resumed equivalence,
    checkpoint reload in a fresh process, MPS tolerance, unit tests.

Every stage is cached as results/phase1/summaries/<name>.json and run
directories are kept under results/phase1/runs/<name>/, so the driver can be
re-run after an interruption without redoing finished work (use --force to redo).

Usage:
    python scripts/run_phase1.py [--out results/phase1] [--seeds 0,1,2] [--force]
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
from neurogenesis.bench import probe  # noqa: E402
from neurogenesis.checkpoint import load_checkpoint  # noqa: E402
from neurogenesis.config import Config, apply_overrides, load_config  # noqa: E402
from neurogenesis.data.prepare import prepare_tinystories  # noqa: E402
from neurogenesis.train import train  # noqa: E402


def log(msg: str) -> None:
    print(f"[bench] {msg}", flush=True)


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
        "metrics_a": a["meta"].get("metrics"),
        "metrics_b": b["meta"].get("metrics"),
        "metrics_equal": a["meta"].get("metrics") == b["meta"].get("metrics"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "phase1"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--force", action="store_true", help="redo every stage (deletes stage run dirs)")
    ap.add_argument("--skip-probes", action="store_true")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]

    cfg_tiny = load_config(ROOT / "configs" / "tiny.yaml")
    cfg_tiny_mem = load_config(ROOT / "configs" / "tiny_memory.yaml")
    cfg_synth = load_config(ROOT / "configs" / "synthetic_baseline.yaml")
    cfg_synth_mem = load_config(ROOT / "configs" / "synthetic_memory.yaml")
    cfg_small = load_config(ROOT / "configs" / "small.yaml")

    # -- data ---------------------------------------------------------------
    data_meta = prepare_tinystories(cfg_tiny, log=log)
    log(f"data fingerprint {data_meta['fingerprint'][:12]} revision {data_meta['revision'][:12]}")

    # -- probes -------------------------------------------------------------
    probes: dict = {}
    if not args.skip_probes:
        probe_specs = [
            ("tiny_baseline_cpu", cfg_tiny, "cpu", 3, 10),
            ("tiny_baseline_mps", cfg_tiny, "mps", 5, 15),
            (
                "tiny_memory_full_mps",
                apply_overrides(cfg_tiny, ["memory.enabled=true", "train.mode=full"]),
                "mps",
                5,
                15,
            ),
            ("small_baseline_cpu", cfg_small, "cpu", 2, 5),
            ("small_baseline_mps", cfg_small, "mps", 3, 8),
        ]
        for name, cfg, device, warmup, iters in probe_specs:
            if device == "mps" and not torch.backends.mps.is_available():
                log(f"skip probe {name}: MPS unavailable")
                continue
            path = out / "summaries" / f"probe_{name}.json"
            if path.is_file() and not args.force:
                probes[name] = json.loads(path.read_text())
                log(f"reuse probe {name}")
                continue
            log(f"probe {name}")
            res = probe(cfg, device=device, warmup=warmup, iters=iters, log=log)
            res["name"] = name
            _write_json(path, res)
            probes[name] = res

    # -- TinyStories baseline runs -----------------------------------------
    lm_baseline: dict[str, dict] = {}
    for s in seeds:
        name = f"tiny_baseline_seed{s}"
        cfg = apply_overrides(cfg_tiny, [f"train.seed={s}", "train.device=cpu"])
        lm_baseline[str(s)] = cached(out, name, lambda cfg=cfg, name=name: fresh_train(cfg, out / "runs" / name), args.force)

    # -- TinyStories memory runs on frozen anchors -------------------------
    lm_memory: dict[str, dict] = {}
    for s in seeds:
        name = f"tiny_memory_seed{s}"
        anchor = out / "runs" / f"tiny_baseline_seed{s}" / "checkpoints" / "last"
        cfg = apply_overrides(cfg_tiny_mem, [f"train.seed={s}", "train.device=cpu"])
        lm_memory[str(s)] = cached(
            out,
            name,
            lambda cfg=cfg, name=name, anchor=anchor: fresh_train(cfg, out / "runs" / name, init_from=anchor),
            args.force,
        )

    # -- synthetic task runs ------------------------------------------------
    synth_baseline: dict[str, dict] = {}
    synth_memory: dict[str, dict] = {}
    for s in seeds:
        name = f"synth_baseline_seed{s}"
        cfg = apply_overrides(cfg_synth, [f"train.seed={s}"])
        synth_baseline[str(s)] = cached(
            out, name, lambda cfg=cfg, name=name: fresh_train(cfg, out / "runs" / name), args.force
        )
        name_m = f"synth_memory_seed{s}"
        cfg_m = apply_overrides(cfg_synth_mem, [f"train.seed={s}"])
        synth_memory[str(s)] = cached(
            out, name_m, lambda cfg=cfg_m, name=name_m: fresh_train(cfg, out / "runs" / name), args.force
        )

    # -- verification -------------------------------------------------------
    def verify_repeat() -> dict:
        cfg = apply_overrides(cfg_tiny, ["train.seed=0", "train.device=cpu"])
        run_dir = out / "verify" / "repeat_tiny_baseline_seed0"
        summary = fresh_train(cfg, run_dir, log=log)
        cmp = compare_checkpoints(
            out / "runs" / "tiny_baseline_seed0" / "checkpoints" / "last", run_dir / "checkpoints" / "last"
        )
        return {"summary": summary, "comparison": cmp}

    verify_repeat_res = cached(out, "verify_repeat", verify_repeat, args.force)

    def verify_resume() -> dict:
        cfg = apply_overrides(cfg_tiny, ["train.seed=0", "train.device=cpu"])
        partial_dir = out / "verify" / "resume_partial"
        resumed_dir = out / "verify" / "resume_full"
        partial = fresh_train(cfg, partial_dir, stop_at=150, log=log)
        partial_ckpt = partial_dir / "checkpoints" / "last"
        partial_meta_step = load_checkpoint(partial_ckpt)["meta"]["step"]
        if resumed_dir.exists():
            shutil.rmtree(resumed_dir)
        resumed = train(cfg, resumed_dir, resume=partial_ckpt, stop_at=None, log=log)
        cmp = compare_checkpoints(
            out / "runs" / "tiny_baseline_seed0" / "checkpoints" / "last", resumed_dir / "checkpoints" / "last"
        )
        return {
            "partial_steps": partial["steps_completed"],
            "partial_checkpoint_step": partial_meta_step,
            "resumed_summary": resumed,
            "comparison": cmp,
        }

    verify_resume_res = cached(out, "verify_resume", verify_resume, args.force)

    def verify_reload() -> dict:
        ckpt = out / "runs" / "tiny_baseline_seed0" / "checkpoints" / "last"
        cmd = [
            sys.executable,
            "-m",
            "neurogenesis",
            "eval",
            "--config",
            str(ROOT / "configs" / "tiny.yaml"),
            "--checkpoint",
            str(ckpt),
            "--set",
            "train.device=cpu",
        ]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"fresh-process eval failed:\n{proc.stderr[-3000:]}")
        payload = json.loads(proc.stdout[proc.stdout.index("{") :])
        summary = json.loads((out / "runs" / "tiny_baseline_seed0" / "summary.json").read_text())
        original = summary["last_eval"]["val"]
        diffs = {k: abs(payload["metrics"][k] - original[k]) for k in ("loss", "bpb")}
        return {
            "command": " ".join(cmd),
            "checkpoint": str(ckpt),
            "reloaded_metrics": payload["metrics"],
            "original_metrics": original,
            "abs_diff": diffs,
            "exact": payload["metrics"] == original,
        }

    verify_reload_res = cached(out, "verify_reload", verify_reload, args.force)

    def verify_mps_tolerance() -> dict:
        if not torch.backends.mps.is_available():
            return {"available": False}
        overrides = [
            "train.seed=0",
            "train.device=mps",
            "train.steps=30",
            "train.warmup_steps=5",
            "train.eval_every=30",
            "train.log_every=30",
            "train.save_every=30",
        ]
        cfg = apply_overrides(cfg_tiny, overrides)
        a_dir = out / "verify" / "mps_repeat_a"
        b_dir = out / "verify" / "mps_repeat_b"
        sa = fresh_train(cfg, a_dir, log=log)
        sb = fresh_train(cfg, b_dir, log=log)
        cmp = compare_checkpoints(a_dir / "checkpoints" / "last", b_dir / "checkpoints" / "last")
        val_a = sa["last_eval"]["val"]
        val_b = sb["last_eval"]["val"]
        return {
            "available": True,
            "steps": 30,
            "overrides": overrides,
            "comparison": cmp,
            "val_loss_abs_diff": abs(val_a["loss"] - val_b["loss"]),
            "val_bpb_abs_diff": abs(val_a["bpb"] - val_b["bpb"]),
        }

    verify_mps_res = cached(out, "verify_mps_tolerance", verify_mps_tolerance, args.force)

    def verify_unit_tests() -> dict:
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-4:]
        return {"command": "python3 -m unittest discover -s tests", "returncode": proc.returncode, "tail": tail}

    verify_tests_res = cached(out, "verify_unit_tests", verify_unit_tests, args.force)

    # -- aggregate ----------------------------------------------------------
    def _compact(summary: dict) -> dict:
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
            "final_gates",
            "wall_time_s",
        )
        return {k: summary.get(k) for k in keep}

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
        "probes": probes,
        "runs": {
            "lm_baseline": {k: _compact(v) for k, v in lm_baseline.items()},
            "lm_memory": {k: _compact(v) for k, v in lm_memory.items()},
            "synthetic_baseline": {k: _compact(v) for k, v in synth_baseline.items()},
            "synthetic_memory": {k: _compact(v) for k, v in synth_memory.items()},
        },
        "verification": {
            "repeat_cpu": verify_repeat_res,
            "resume_cpu": verify_resume_res,
            "reload_fresh_process": verify_reload_res,
            "mps_tolerance": verify_mps_res,
            "unit_tests": verify_tests_res,
        },
    }
    _write_json(out / "results.json", results)
    log(f"wrote {out / 'results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

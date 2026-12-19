#!/usr/bin/env python3
"""Phase 2 reference benchmark driver.

Runs on the CPU reference environment:
  - episodic paired-associate recall: cortex baseline, cortex + hippocampus,
    and two ablations (no episodic store / no learned associative slots), 3 seeds,
  - generalization of the hippocampal model to stream lengths 1..16,
  - a shuffled-memory control (every stored association deliberately wrong),
  - language-model communication diagnostic: hippocampus trained on top of the
    frozen Phase 1 TinyStories anchors, 3 seeds,
  - verification: bitwise repeatability, interrupted+resumed equivalence,
    episodic-state persistence and tamper detection, unit tests.

Stages are cached as results/phase2/summaries/<name>.json; run directories live
under results/phase2/runs/<name>/. Re-run after an interruption reuses finished
stages (use --force to redo).

Usage:
    python scripts/run_phase2.py [--out results/phase2] [--seeds 0,1,2] [--force]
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
from neurogenesis.checkpoint import load_checkpoint, load_into_model, read_meta  # noqa: E402
from neurogenesis.config import Config, apply_overrides, load_config  # noqa: E402
from neurogenesis.data.episodic import sample_episodic_streams  # noqa: E402
from neurogenesis.data.prepare import prepare_tinystories  # noqa: E402
from neurogenesis.episodic_state import load_episodic_state, save_episodic_state  # noqa: E402
from neurogenesis.eval import evaluate_episodic  # noqa: E402
from neurogenesis.model import HippocampalLM  # noqa: E402
from neurogenesis.train import train  # noqa: E402

CPU = torch.device("cpu")


def log(msg: str) -> None:
    print(f"[bench2] {msg}", flush=True)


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


def run_json(run_dir: Path) -> dict:
    path = run_dir / "metrics.jsonl"
    rows = []
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return {"metrics": rows}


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
        "hippocampus_stats",
        "final_gates",
        "wall_time_s",
    )
    return {k: summary.get(k) for k in keep}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "phase2"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--anchors",
        default="auto",
        choices=("auto", "phase1", "retrain"),
        help="where TinyStories anchors come from: reuse results/phase1 if present (auto/phase1) or train fresh",
    )
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    device = CPU

    cfg_ep_base = load_config(ROOT / "configs" / "episodic_baseline.yaml")
    cfg_ep_hippo = load_config(ROOT / "configs" / "episodic_hippocampus.yaml")
    cfg_tiny = load_config(ROOT / "configs" / "tiny.yaml")
    cfg_lm_hippo = load_config(ROOT / "configs" / "tiny_hippocampus.yaml")

    # -- data (needed for anchors and the LM diagnostic) --------------------
    data_meta = prepare_tinystories(cfg_tiny, log=log)
    log(f"data fingerprint {data_meta['fingerprint'][:12]} revision {data_meta['revision'][:12]}")

    # -- TinyStories anchors -------------------------------------------------
    def anchor_for(seed: int) -> tuple[Path, str]:
        p1 = ROOT / "results" / "phase1" / "runs" / f"tiny_baseline_seed{seed}" / "checkpoints" / "last"
        if args.anchors in ("auto", "phase1") and p1.is_dir():
            try:
                meta = read_meta(p1)
                if (
                    meta.get("kind") == "baseline"
                    and meta.get("data_fingerprint") == data_meta["fingerprint"]
                    and meta["config"]["model"] == cfg_tiny.to_dict()["model"]
                    and int(meta["step"]) == cfg_tiny.train.steps
                ):
                    return p1, "phase1"
            except (OSError, ValueError, KeyError):
                pass
        if args.anchors == "phase1":
            raise RuntimeError(f"Phase 1 anchor for seed {seed} not found at {p1}")
        name = f"anchor_tiny_seed{seed}"
        run_dir = out / "runs" / name
        cfg = apply_overrides(cfg_tiny, [f"train.seed={seed}", "train.device=cpu"])
        cached(out, name, lambda cfg=cfg, run_dir=run_dir: fresh_train(cfg, run_dir), args.force)
        return run_dir / "checkpoints" / "last", "phase2"

    anchors: dict[str, dict] = {}
    for s in seeds:
        path, src = anchor_for(s)
        meta = read_meta(path)
        val = (meta.get("metrics") or {}).get("val") or {}
        anchors[str(s)] = {
            "seed": s,
            "path": str(path),
            "source": src,
            "step": int(meta["step"]),
            "val_bpb": val.get("bpb"),
            "val_loss": val.get("loss"),
        }
        log(f"anchor seed {s}: {src} {path}")

    # -- episodic runs -------------------------------------------------------
    ep_runs: dict[str, dict[str, dict]] = {
        "baseline": {},
        "hippocampus": {},
        "no_episodic": {},
        "no_associative": {},
    }
    for s in seeds:
        specs = [
            (
                "baseline",
                cfg_ep_base,
                [f"train.seed={s}", "train.device=cpu"],
                f"episodic_baseline_seed{s}",
            ),
            (
                "hippocampus",
                cfg_ep_hippo,
                [f"train.seed={s}", "train.device=cpu"],
                f"episodic_hippocampus_seed{s}",
            ),
            (
                "no_episodic",
                cfg_ep_hippo,
                [f"train.seed={s}", "train.device=cpu", "hippocampus.use_episodic=false"],
                f"episodic_hippocampus_noepisodic_seed{s}",
            ),
            (
                "no_associative",
                cfg_ep_hippo,
                [f"train.seed={s}", "train.device=cpu", "hippocampus.use_associative=false"],
                f"episodic_hippocampus_noassoc_seed{s}",
            ),
        ]
        for label, base_cfg, overrides, name in specs:
            cfg = apply_overrides(base_cfg, overrides)
            run_dir = out / "runs" / name
            summary = cached(out, name, lambda cfg=cfg, run_dir=run_dir: fresh_train(cfg, run_dir), args.force)
            ep_runs[label][str(s)] = summary

    # -- episodic generalization + shuffled-memory control -------------------
    def generalization() -> dict:
        res: dict[str, dict] = {}
        for s in seeds:
            ckpt = out / "runs" / f"episodic_hippocampus_seed{s}" / "checkpoints" / "last"
            model = HippocampalLM(cfg_ep_hippo.model, cfg_ep_hippo.hippocampus)
            load_into_model(ckpt, model, restore_rng=False)
            model.eval()
            rows: dict[str, dict] = {}
            for pairs in (1, 2, 4, 8, 16):
                rows[str(pairs)] = evaluate_episodic(
                    model,
                    cfg_ep_hippo.data,
                    n_streams=256,
                    n_pairs=pairs,
                    batch_size=64,
                    device=device,
                )
            rows["shuffled_pairs4"] = evaluate_episodic(
                model,
                cfg_ep_hippo.data,
                n_streams=256,
                n_pairs=4,
                batch_size=64,
                device=device,
                memory_control="shuffle",
            )
            res[str(s)] = rows
        return res

    gen_res = cached(out, "episodic_generalization", generalization, args.force)

    # -- language-model hippocampal diagnostic -------------------------------
    lm_runs: dict[str, dict] = {}
    for s in seeds:
        anchor = Path(anchors[str(s)]["path"])
        cfg = apply_overrides(cfg_lm_hippo, [f"train.seed={s}", "train.device=cpu"])
        name = f"lm_hippocampus_seed{s}"
        run_dir = out / "runs" / name
        lm_runs[str(s)] = cached(
            out, name, lambda cfg=cfg, run_dir=run_dir, anchor=anchor: fresh_train(cfg, run_dir, init_from=anchor), args.force
        )

    # -- verification --------------------------------------------------------
    def verify_episodic_determinism() -> dict:
        overrides = [
            "train.seed=0",
            "train.device=cpu",
            "train.steps=300",
            "train.warmup_steps=20",
            "train.eval_every=300",
            "train.log_every=300",
            "train.save_every=300",
        ]
        cfg = apply_overrides(cfg_ep_hippo, overrides)
        a_dir = out / "verify" / "episodic_repeat_a"
        b_dir = out / "verify" / "episodic_repeat_b"
        sa = fresh_train(cfg, a_dir, log=log)
        sb = fresh_train(cfg, b_dir, log=log)
        repeat_cmp = compare_checkpoints(a_dir / "checkpoints" / "last", b_dir / "checkpoints" / "last")

        full_dir = out / "verify" / "episodic_resume_full"
        partial_dir = out / "verify" / "episodic_resume_partial"
        sf = fresh_train(cfg, full_dir, log=log)
        sp = fresh_train(cfg, partial_dir, stop_at=120, log=log)
        partial_ckpt = partial_dir / "checkpoints" / "last"
        partial_step = load_checkpoint(partial_ckpt)["meta"]["step"]
        resumed_dir = out / "verify" / "episodic_resume_continued"
        if resumed_dir.exists():
            shutil.rmtree(resumed_dir)
        sr = train(cfg, resumed_dir, resume=partial_ckpt, log=log)
        resume_cmp = compare_checkpoints(full_dir / "checkpoints" / "last", resumed_dir / "checkpoints" / "last")
        return {
            "overrides": overrides,
            "repeat_summary": compact(sa),
            "repeat_comparison": repeat_cmp,
            "resume": {
                "partial_steps": sp["steps_completed"],
                "partial_checkpoint_step": partial_step,
                "resumed_summary": compact(sr),
                "comparison": resume_cmp,
            },
        }

    verify_det = cached(out, "verify_episodic_determinism", verify_episodic_determinism, args.force)

    def verify_episodic_state() -> dict:
        ckpt = out / "runs" / "episodic_hippocampus_seed0" / "checkpoints" / "last"
        model_a = HippocampalLM(cfg_ep_hippo.model, cfg_ep_hippo.hippocampus)
        load_into_model(ckpt, model_a, restore_rng=False)
        model_a.eval()
        gen = torch.Generator().manual_seed(999)
        batch = sample_episodic_streams(cfg_ep_hippo.data, 8, 4, gen)
        with torch.no_grad():
            exp = batch["experiences"]
            keys, values = model_a.encode_experiences(exp)
            model_a.reset_episodic(8)
            model_a.write_experiences(keys.reshape(8, 4, -1), values.reshape(8, 4, -1))
            queries = batch["queries"]
            logits_a = model_a.query_with_feedback(queries).clone()
            save_dir = out / "verify" / "episodic_state"
            state_meta = save_episodic_state(save_dir, model_a.hippocampus)

        model_b = HippocampalLM(cfg_ep_hippo.model, cfg_ep_hippo.hippocampus)
        load_into_model(ckpt, model_b, restore_rng=False)
        model_b.eval()
        with torch.no_grad():
            logits_unloaded = model_b.query_with_feedback(queries).clone()
        loaded_meta = load_episodic_state(save_dir, model_b.hippocampus)
        with torch.no_grad():
            logits_b = model_b.query_with_feedback(queries).clone()

        # tamper detection on a copy
        tamper_dir = out / "verify" / "episodic_state_tampered"
        if tamper_dir.exists():
            shutil.rmtree(tamper_dir)
        shutil.copytree(save_dir, tamper_dir)
        state_file = tamper_dir / "episodic.safetensors"
        raw = bytearray(state_file.read_bytes())
        raw[-1] ^= 0xFF
        state_file.write_bytes(bytes(raw))
        tampered_rejected = False
        tamper_error = None
        try:
            load_episodic_state(tamper_dir, model_b.hippocampus)
        except ValueError as exc:
            tampered_rejected = True
            tamper_error = str(exc)
        return {
            "checkpoint": str(ckpt),
            "state_meta": state_meta,
            "reloaded_meta": loaded_meta,
            "logits_identical_after_restore": bool(torch.equal(logits_a, logits_b)),
            "max_abs_logit_diff": float((logits_a - logits_b).abs().max().item()),
            "unloaded_differs": not bool(torch.equal(logits_a, logits_unloaded)),
            "unloaded_max_abs_logit_diff": float((logits_a - logits_unloaded).abs().max().item()),
            "tampered_state_rejected": tampered_rejected,
            "tamper_error": tamper_error,
        }

    verify_state = cached(out, "verify_episodic_state", verify_episodic_state, args.force)

    def verify_unit_tests() -> dict:
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-4:]
        return {
            "command": "python3 -m unittest discover -s tests",
            "returncode": proc.returncode,
            "tail": tail,
        }

    verify_tests = cached(out, "verify_unit_tests", verify_unit_tests, args.force)

    # -- aggregate -----------------------------------------------------------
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
        "episodic": {
            label: {s: compact(v) for s, v in runs.items()} for label, runs in ep_runs.items()
        },
        "episodic_generalization": gen_res,
        "language_model": {
            "anchors": anchors,
            "hippocampus": {s: compact(v) for s, v in lm_runs.items()},
        },
        "verification": {
            "episodic_determinism": verify_det,
            "episodic_state_persistence": verify_state,
            "unit_tests": verify_tests,
        },
    }
    _write_json(out / "results.json", results)
    log(f"wrote {out / 'results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

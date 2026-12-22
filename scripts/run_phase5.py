#!/usr/bin/env python3
"""Phase 5 reference benchmark driver (dynamic Mixture-of-Experts).

Runs on the CPU reference environment:
  - multi-domain anchors (3 seeds): briefly trained plain transformer cortex;
  - specialization + cooperation + hippocampal routing (3 seeds): three
    identity-preserving transformer-layer experts are trained one per domain
    with a frozen cortex; forced-expert profiles show specialization; the
    hippocampal router is then trained on the task mixture and compared with
    an MLP router control using the same trained experts;
  - dynamically created experts (3 seeds each): the Phase 4-style manager
    proposes, inserts identity-preservingly, trains only the new expert, and
    validates/saves or rolls back on the multi-domain task, the synthetic
    recall task and the frozen Phase 1 TinyStories anchors;
  - a strict-gate rejection control on the synthetic task (exact rollback);
  - verification: identity of expert insertion after training and at initial
    construction, bitwise pipeline repetition, fresh-process reload of a
    trained specialization checkpoint, and unit tests.

Expensive stages are cached as results/phase5/summaries/<name>.json; run
directories live under results/phase5/runs/<name>/. Re-run after interruption
reuses finished stages (use --force to redo).

Usage:
    python scripts/run_phase5.py [--out results/phase5] [--seeds 0,1,2] [--force]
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
from neurogenesis.data.multidomain import multidomain_train_batch  # noqa: E402
from neurogenesis.data.prepare import prepare_tinystories  # noqa: E402
from neurogenesis.model import MoELM, TransformerLM, make_expert  # noqa: E402
from neurogenesis.moe import (  # noqa: E402
    MoEManager,
    evaluate_model,
    expert_domain_matrix,
    load_moe_checkpoint,
    routing_stats,
    save_moe_checkpoint,
    train_expert,
    train_router,
)
from neurogenesis.seeding import set_seed  # noqa: E402
from neurogenesis.train import train  # noqa: E402

CPU = torch.device("cpu")
LAYER_ID = "d-1"


def log(msg: str) -> None:
    print(f"[bench5] {msg}", flush=True)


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
        "layer_id": r.layer_id,
        "expert_id": r.expert_id,
        "kind": r.kind,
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
        "frozen_intact": r.frozen_intact,
        "trained_steps": r.trained_steps,
        "train_loss_first": r.train_loss_first,
        "train_loss_last": r.train_loss_last,
        "reason": r.reason,
        "elapsed_s": r.elapsed_s,
        "architecture": r.architecture,
        "checkpoint": r.checkpoint,
    }


def _compact_eval(val: dict) -> dict:
    raw = val.get("raw", {})
    out = {"score": float(val["score"]), "direction": val["direction"]}
    if "per_domain" in raw:
        out["per_domain"] = {
            name: {"accuracy": d["accuracy"], "loss": d["loss"]}
            for name, d in raw["per_domain"].items()
        }
    return out


def _compact_matrix(mat: dict) -> dict:
    out = {}
    for eid, rec in mat.items():
        rm = rec["raw"]
        out[eid] = {
            "kind": rec["kind"],
            "score": float(rec["score"]),
            "per_domain": {
                name: {"accuracy": d["accuracy"], "loss": d["loss"]}
                for name, d in rm.get("per_domain", {}).items()
            },
        }
    return out


def _routing_alignment(stats: dict, domains: list[str]) -> dict:
    per_domain = {}
    order = stats["expert_order"]
    for i, domain in enumerate(domains):
        designated = order[i] if i < len(order) else None
        share = stats["per_domain"][domain]["argmax_share"]
        per_domain[domain] = {
            "designated": designated,
            "designated_share": float(share.get(designated, 0.0)) if designated else 0.0,
            "argmax_share": share,
            "mean_gates": stats["per_domain"][domain]["mean_gates"],
            "mean_active_experts": stats["per_domain"][domain]["mean_active_experts"],
            "coactivation_rate": stats["per_domain"][domain]["coactivation_rate"],
        }
    values = [v["designated_share"] for v in per_domain.values()]
    return {
        "per_domain": per_domain,
        "mean_designated_share": float(sum(values) / len(values)) if values else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "phase5"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]

    cfg_anchor = load_config(ROOT / "configs" / "moe_multidomain_anchor.yaml")
    cfg_spec = load_config(ROOT / "configs" / "moe_specialization.yaml")
    cfg_synth = load_config(ROOT / "configs" / "moe_synthetic.yaml")
    cfg_tiny = load_config(ROOT / "configs" / "moe_tiny.yaml")
    cfg_tiny_data = load_config(ROOT / "configs" / "tiny.yaml")

    data_meta = prepare_tinystories(cfg_tiny_data, log=log)
    data_fp = data_meta["fingerprint"]
    log(f"data fingerprint {data_fp[:12]} revision {data_meta['revision'][:12]}")

    # -- fixed anchor references ---------------------------------------------
    anchors: dict[str, dict] = {"multidomain": {}, "tinystories": {}, "synthetic": {}}
    anchor_sd: dict[str, dict[str, dict]] = {"multidomain": {}, "tinystories": {}, "synthetic": {}}

    for seed in seeds:
        # Phase 1 TinyStories anchor (frozen reference cortex).
        p1 = ROOT / "results" / "phase1" / "runs" / f"tiny_baseline_seed{seed}" / "checkpoints" / "last"
        if not p1.is_dir():
            raise RuntimeError(f"Phase 1 TinyStories anchor not found at {p1}; run Phase 1 first")
        meta1 = read_meta(p1)
        payload1 = load_checkpoint(p1)
        anchors["tinystories"][str(seed)] = {
            "seed": seed,
            "source": "phase1",
            "path": str(p1),
            "step": int(meta1["step"]),
            "val_bpb": meta1["metrics"]["val"]["bpb"],
        }
        anchor_sd["tinystories"][str(seed)] = payload1["state_dict"]

        # Phase 3 synthetic anchor (frozen reference cortex).
        p3 = ROOT / "results" / "phase3" / "runs" / f"synth_baseline_matched_seed{seed}" / "checkpoints" / "last"
        if not p3.is_dir():
            raise RuntimeError(f"Phase 3 synthetic anchor not found at {p3}; run Phase 3 first")
        meta3 = read_meta(p3)
        payload3 = load_checkpoint(p3)
        anchors["synthetic"][str(seed)] = {
            "seed": seed,
            "source": "phase3",
            "path": str(p3),
            "step": int(meta3["step"]),
            "val_accuracy": meta3["metrics"]["synthetic_eval"]["accuracy"],
        }
        anchor_sd["synthetic"][str(seed)] = payload3["state_dict"]

    # -- A. multi-domain anchors (short train, 3 seeds) -----------------------
    for seed in seeds:
        def run_anchor(seed=seed) -> dict:
            cfg = apply_overrides(cfg_anchor, [f"train.seed={seed}", "train.device=cpu"])
            run_dir = out / "runs" / f"multidomain_anchor_seed{seed}"
            if run_dir.exists():
                shutil.rmtree(run_dir)
            summary = train(cfg, run_dir, log=log)
            meta = read_meta(run_dir / "checkpoints" / "last")
            payload = {
                "seed": seed,
                "name": f"multidomain_anchor_seed{seed}",
                "path": str(run_dir / "checkpoints" / "last"),
                "step": int(meta["step"]),
                "train_recall_accuracy": summary["last_eval"]["multidomain_eval"]["accuracy"],
                "run_dir": str(run_dir),
            }
            _write_json(run_dir / "summary.json", payload)
            return payload

        res = cached(out, f"anchor_multidomain_seed{seed}", run_anchor, args.force)
        anchors["multidomain"][str(seed)] = res
        anchor_sd["multidomain"][str(seed)] = load_checkpoint(res["path"])["state_dict"]

    # -- B. specialization + hippocampal routing + MLP control (per seed) -----
    specialization: dict[str, dict] = {}

    def run_specialization(seed: int) -> dict:
        cfg = apply_overrides(cfg_spec, [f"moe.seed={seed}"])
        cfg_mlp = apply_overrides(cfg, ["moe.router=mlp"])
        run_dir = out / "runs" / f"moe_specialization_seed{seed}"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        school = time.perf_counter()

        set_seed(seed)
        model = MoELM(cfg.model, cfg.moe).to(CPU)
        model.load_cortex_state_dict(
            {k: v.clone() for k, v in anchor_sd["multidomain"][str(seed)].items()}
        )
        anchor_eval = _compact_eval(evaluate_model(model, cfg, None, CPU))

        domains = list(cfg.data.multidomain_domains)
        expert_training: list[dict] = []
        for i, domain in enumerate(domains):
            eid = f"e{i}"
            seed_offset = int(cfg.moe.seed) + int(cfg.moe.train_steps) * (i + 1)
            info = train_expert(
                model,
                LAYER_ID,
                eid,
                cfg,
                None,
                CPU,
                seed_offset=seed_offset,
                domains=[domain],
                force_gate=True,
            )
            expert_training.append(
                {
                    "expert_id": eid,
                    "domain": domain,
                    "steps": info["steps"],
                    "trainable_params": info["trainable_params"],
                    "loss_first": info["loss_first"],
                    "loss_last": info["loss_last"],
                }
            )
            log(
                f"[specialization seed {seed}] trained {eid} on {domain}: "
                f"loss {info['loss_first']:.3f} -> {info['loss_last']:.3f}"
            )

        forced = expert_domain_matrix(model, cfg, device=CPU)[LAYER_ID]
        forced_matrix = _compact_matrix(forced)
        pre_router_eval = _compact_eval(evaluate_model(model, cfg, None, CPU))

        router_info = train_router(model, cfg, None, CPU, seed_offset=int(cfg.moe.seed))
        post_router_eval = _compact_eval(evaluate_model(model, cfg, None, CPU))
        hippo_stats = routing_stats(model, cfg, device=CPU)[LAYER_ID]
        hippo_alignment = _routing_alignment(hippo_stats, domains)

        ckpt_path = run_dir / "checkpoints" / "last"
        save_moe_checkpoint(
            ckpt_path,
            model,
            cfg,
            step=1,
            metrics={
                "accuracy": post_router_eval["score"],
                "raw": post_router_eval,
                "routing_alignment": hippo_alignment,
            },
            extra={"stage": "specialization", "seed": int(seed)},
        )

        # MLP router control: same cortex + trained experts, fresh MLP router.
        set_seed(seed)
        mlp_model = MoELM(cfg_mlp.model, cfg_mlp.moe).to(CPU)
        model_sd = model.state_dict()
        mlp_sd = mlp_model.state_dict()
        for key in mlp_sd:
            if ".router." not in key:
                mlp_sd[key] = model_sd[key].clone()
        mlp_model.load_state_dict(mlp_sd, strict=True)
        mlp_router_info = train_router(mlp_model, cfg_mlp, None, CPU, seed_offset=int(cfg.moe.seed))
        mlp_eval = _compact_eval(evaluate_model(mlp_model, cfg_mlp, None, CPU))
        mlp_stats = routing_stats(mlp_model, cfg_mlp, device=CPU)[LAYER_ID]
        mlp_alignment = _routing_alignment(mlp_stats, domains)

        best_single_expert = max(v["score"] for v in forced_matrix.values())
        cooperation = {
            "anchor_accuracy": anchor_eval["score"],
            "best_single_expert_accuracy": float(best_single_expert),
            "pre_router_accuracy": pre_router_eval["score"],
            "post_router_accuracy": post_router_eval["score"],
            "improvement_over_anchor": float(post_router_eval["score"] - anchor_eval["score"]),
            "improvement_over_best_expert": float(post_router_eval["score"] - best_single_expert),
            "pre_router_per_domain": pre_router_eval.get("per_domain", {}),
        }

        payload = {
            "seed": seed,
            "anchor": anchors["multidomain"][str(seed)],
            "domains": domains,
            "layer_id": LAYER_ID,
            "expert_training": expert_training,
            "anchor_eval": anchor_eval,
            "forced_expert_matrix": forced_matrix,
            "pre_router_eval": pre_router_eval,
            "router_training": router_info,
            "post_router_eval": post_router_eval,
            "routing_stats": hippo_stats,
            "routing_alignment": hippo_alignment,
            "checkpoint": str(ckpt_path),
            "mlp_control": {
                "router_training": mlp_router_info,
                "eval": mlp_eval,
                "routing_stats": mlp_stats,
                "routing_alignment": mlp_alignment,
            },
            "cooperation": cooperation,
            "final": {
                "architecture": model.architecture(),
                "experts": model.expert_stats(),
            },
            "run_dir": str(run_dir),
            "wall_time_s": round(time.perf_counter() - school, 2),
        }
        _write_json(run_dir / "summary.json", payload)
        return payload

    for seed in seeds:
        specialization[str(seed)] = cached(
            out, f"moe_specialization_seed{seed}", lambda seed=seed: run_specialization(seed), args.force
        )

    # -- C. dynamically created experts (multi-domain, synthetic, TinyStories) -
    def _run_dynamic(
        name: str,
        cfg,
        anchor_source: str,
        seed: int,
        partial: str = "",
    ) -> dict:
        run_dir = out / "runs" / name
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        set_seed(seed)
        model = MoELM(cfg.model, cfg.moe).to(CPU)
        model.load_cortex_state_dict(
            {k: v.clone() for k, v in anchor_sd[anchor_source][str(seed)].items()}
        )
        manager = MoEManager(model, cfg, device=CPU, log=log)
        manager.set_checkpoint_dir(run_dir / "checkpoints")
        before_eval = _compact_eval(manager.evaluate())
        records = manager.run(**({"max_rounds": 1} if partial else {}))
        final_eval = _compact_eval(manager.evaluate())
        payload = {
            "seed": seed,
            "name": name,
            "anchor": anchors[anchor_source][str(seed)],
            "config": cfg.to_dict(),
            "before_eval": before_eval,
            "history": [_compact_record(r) for r in records],
            "final_eval": final_eval,
            "final": {
                "architecture": manager.current_architecture(),
                "experts": manager.model.expert_stats(),
                "accepted": manager.summary()["accepted"],
                "attempts": manager.summary()["attempts"],
            },
            "proposer": manager.summary()["proposer"],
            "run_dir": str(run_dir),
            "wall_time_s": round(time.perf_counter() - started, 2),
        }
        _write_json(run_dir / "summary.json", payload)
        return payload

    dynamic_multidomain: dict[str, dict] = {}
    for seed in seeds:
        def run_dyn_md(seed=seed) -> dict:
            cfg = apply_overrides(
                cfg_spec,
                [
                    f"moe.seed={seed}",
                    "moe.initial_kinds=[transformer_layer]",
                    "moe.allowed_kinds=[transformer_layer]",
                    "moe.max_experts=2",
                    "moe.max_rounds=1",
                    "moe.max_new_params=60000",
                    "moe.train_steps=1500",
                    "moe.warmup_steps=75",
                    "moe.balance_weight=0.5",
                ],
            )
            return _run_dynamic(f"moe_dynamic_multidomain_seed{seed}", cfg, "multidomain", seed)

        dynamic_multidomain[str(seed)] = cached(
            out, f"dynamic_multidomain_seed{seed}", run_dyn_md, args.force
        )

    dynamic_synthetic: dict[str, dict] = {}
    for seed in seeds:
        def run_dyn_synth(seed=seed) -> dict:
            cfg = apply_overrides(cfg_synth, [f"moe.seed={seed}"])
            return _run_dynamic(f"moe_dynamic_synthetic_seed{seed}", cfg, "synthetic", seed)

        dynamic_synthetic[str(seed)] = cached(
            out, f"dynamic_synthetic_seed{seed}", run_dyn_synth, args.force
        )

    dynamic_tiny: dict[str, dict] = {}
    for seed in seeds:
        def run_dyn_tiny(seed=seed) -> dict:
            cfg = apply_overrides(cfg_tiny, [f"moe.seed={seed}"])
            return _run_dynamic(f"moe_dynamic_tiny_seed{seed}", cfg, "tinystories", seed)

        dynamic_tiny[str(seed)] = cached(
            out, f"dynamic_tiny_seed{seed}", run_dyn_tiny, args.force
        )

    # -- D. strict-gate rejection control (synthetic seed 0) ------------------
    def run_rejection_control() -> dict:
        seed = 0
        cfg = apply_overrides(
            cfg_synth,
            [f"moe.seed={seed}", "moe.min_relative_improvement=0.9"],
        )
        run_dir = out / "runs" / "moe_rejection_control_seed0"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        set_seed(seed)
        model = MoELM(cfg.model, cfg.moe).to(CPU)
        model.load_cortex_state_dict(
            {k: v.clone() for k, v in anchor_sd["synthetic"][str(seed)].items()}
        )
        manager = MoEManager(model, cfg, device=CPU, log=log)
        manager.set_checkpoint_dir(run_dir / "checkpoints")
        digest_before = state_dict_digest(manager.model)
        arch_before = manager.current_architecture()
        records = manager.run()
        rec = records[0]
        payload = {
            "seed": seed,
            "threshold": float(cfg.moe.min_relative_improvement),
            "record": _compact_record(rec),
            "digest_equal_after_rollback": bool(state_dict_digest(manager.model) == digest_before),
            "architecture_restored": bool(manager.current_architecture() == arch_before),
            "architecture": manager.current_architecture(),
            "params_after": int(manager.model.expert_stats()["total_params"]),
            "run_dir": str(run_dir),
        }
        _write_json(run_dir / "summary.json", payload)
        return payload

    rejection = cached(out, "rejection_control_seed0", run_rejection_control, args.force)

    # -- E. verification --------------------------------------------------------
    def verify_identity() -> dict:
        cfg = apply_overrides(cfg_spec, ["moe.seed=0"])
        ckpt = specialization["0"]["checkpoint"]
        model, meta = load_moe_checkpoint(ckpt)
        cfg_ckpt = type(cfg_spec).from_dict(meta["config"])
        x, _, _ = multidomain_train_batch(cfg_ckpt.data, 4, 0, 98765)
        x = x.to(CPU)
        model.eval()
        with torch.no_grad():
            before = model(x).detach().clone()
        new_id = model.add_expert(LAYER_ID, "adapter")
        with torch.no_grad():
            after = model(x).detach().clone()
        after_trained = {
            "expert_id": new_id,
            "params": int(model.expert_stats()["layers"][LAYER_ID]["experts"][new_id]["params"]),
            "max_abs_logit_diff": float((after - before).abs().max().item()),
            "exact_equal": bool(torch.equal(after, before)),
        }
        model.remove_expert(LAYER_ID, new_id)
        with torch.no_grad():
            restored = model(x).detach().clone()
        after_trained["restored_exact_equal"] = bool(torch.equal(restored, before))

        # Initial construction identity for every expert kind against the plain cortex.
        init_kinds = {}
        plain = TransformerLM(cfg_ckpt.model).eval()
        plain.load_state_dict(anchor_sd["multidomain"]["0"], strict=True)
        with torch.no_grad():
            anchor_logits = plain(x).detach().clone()
        for kind in ("transformer_layer", "adapter", "memory_layer"):
            kind_cfg = apply_overrides(
                cfg_ckpt,
                [f"moe.initial_kinds=[{kind}]"],
            )
            set_seed(0)
            m = MoELM(kind_cfg.model, kind_cfg.moe).eval()
            m.load_cortex_state_dict(anchor_sd["multidomain"]["0"])
            with torch.no_grad():
                logits = m(x).detach().clone()
            init_kinds[kind] = {
                "params": int(m.expert_stats()["expert_params"]),
                "max_abs_logit_diff": float((logits - anchor_logits).abs().max().item()),
                "exact_equal": bool(torch.equal(logits, anchor_logits)),
            }
        return {"insertion_after_training": after_trained, "initial_construction_all_kinds": init_kinds}

    verify_identity_res = cached(out, "verify_identity", verify_identity, args.force)

    def verify_pipeline_repeat() -> dict:
        cfg = apply_overrides(
            cfg_synth,
            ["moe.seed=0", "moe.max_rounds=1", "moe.max_experts=2", "moe.train_steps=1500", "moe.warmup_steps=75"],
        )
        repeats = []
        for rep in ("a", "b"):
            set_seed(0)
            model = MoELM(cfg.model, cfg.moe).to(CPU)
            model.load_cortex_state_dict(
                {k: v.clone() for k, v in anchor_sd["synthetic"]["0"].items()}
            )
            manager = MoEManager(model, cfg, device=CPU, log=lambda *a, **k: None)
            run_dir = out / "verify" / f"pipeline_repeat_{rep}"
            if run_dir.exists():
                shutil.rmtree(run_dir)
            manager.set_checkpoint_dir(run_dir / "checkpoints")
            records = manager.run(max_rounds=1, max_attempts=1)
            rec = records[0]
            repeats.append(
                {
                    "record": _compact_record(rec),
                    "digest": state_dict_digest(manager.model),
                    "architecture": manager.current_architecture(),
                }
            )
        a, b = repeats
        return {
            "accepted_a": a["record"]["accepted"],
            "accepted_b": b["record"]["accepted"],
            "architectures_equal": a["architecture"] == b["architecture"],
            "weights_bitwise_equal": a["digest"] == b["digest"],
            "score_after_a": a["record"]["score_after"],
            "score_after_b": b["record"]["score_after"],
            "relative_improvement_a": a["record"]["relative_improvement"],
            "relative_improvement_b": b["record"]["relative_improvement"],
            "architecture": a["architecture"],
        }

    verify_repeat_res = cached(out, "verify_pipeline_repeat", verify_pipeline_repeat, args.force)

    def verify_checkpoint_fresh_process() -> dict:
        ckpt = specialization["0"]["checkpoint"]
        code = (
            "import json, sys, torch\n"
            "from neurogenesis.config import Config\n"
            "from neurogenesis.moe import load_moe_checkpoint, evaluate_model\n"
            "model, meta = load_moe_checkpoint(sys.argv[1])\n"
            "cfg = Config.from_dict(meta['config'])\n"
            "val = evaluate_model(model, cfg, None, torch.device('cpu'))\n"
            "print(json.dumps({'score': val['score'], 'per_domain': {k: v['accuracy'] for k, v in val['raw']['per_domain'].items()}, 'architecture': model.architecture(), 'step': meta['step']}))\n"
        )
        proc = subprocess.run([sys.executable, "-c", code, ckpt], cwd=ROOT, capture_output=True, text=True)
        if proc.returncode != 0:
            return {"exact": False, "error": proc.stderr[-2000:], "checkpoint": ckpt}
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        expected = specialization["0"]["post_router_eval"]
        expected_arch = specialization["0"]["final"]["architecture"]
        expected_per_domain = {k: v["accuracy"] for k, v in expected["per_domain"].items()}
        return {
            "checkpoint": ckpt,
            "reloaded_score": payload["score"],
            "expected_score": expected["score"],
            "score_abs_diff": abs(payload["score"] - expected["score"]),
            "per_domain_equal": payload["per_domain"] == expected_per_domain,
            "architecture_equal": payload["architecture"] == expected_arch,
            "exact": bool(
                payload["score"] == expected["score"]
                and payload["per_domain"] == expected_per_domain
                and payload["architecture"] == expected_arch
            ),
        }

    verify_reload_res = cached(out, "verify_checkpoint_fresh_process", verify_checkpoint_fresh_process, args.force)

    def verify_unit_tests() -> dict:
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
            cwd=ROOT,
            capture_output=True,
            text=True,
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
        "configs": {
            "anchor": cfg_anchor.to_dict(),
            "specialization": cfg_spec.to_dict(),
            "synthetic": cfg_synth.to_dict(),
            "tiny": cfg_tiny.to_dict(),
        },
        "anchors": anchors,
        "specialization": specialization,
        "dynamic_multidomain": dynamic_multidomain,
        "dynamic_synthetic": dynamic_synthetic,
        "dynamic_tiny": dynamic_tiny,
        "rejection_control": rejection,
        "verification": {
            "identity": verify_identity_res,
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

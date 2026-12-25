"""Train, probe, evaluate and inspect local Neurogenesis models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .checkpoint import read_meta, verify_checkpoint
from .config import Config, apply_overrides, load_config


def _load(args) -> Config:
    cfg = load_config(args.config)
    return apply_overrides(cfg, getattr(args, "set", None))


def cmd_prepare(args) -> int:
    from .data.prepare import prepare_tinystories

    cfg = _load(args)
    if cfg.data.source != "tinystories":
        print(f"data.source is {cfg.data.source!r}; nothing to prepare.")
        return 0
    meta = prepare_tinystories(cfg, root=args.root, force=args.force, log=print)
    print(json.dumps({k: meta[k] for k in ("fingerprint", "revision", "config", "tokenizer")}, indent=2))
    return 0


def cmd_train(args) -> int:
    from .train import train

    cfg = _load(args)
    summary = train(
        cfg,
        args.run_dir,
        init_from=args.init_from,
        resume=args.resume,
        stop_at=args.stop_at,
        root=args.root,
        log=print,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def cmd_eval(args) -> int:
    import torch

    from .data.lm import load_prepared
    from .data.sessions import make_sessions
    from .eval import evaluate_episodic, evaluate_language_model, evaluate_multidomain, evaluate_synthetic
    from .learning_eval import evaluate_sessions
    from .seeding import resolve_device, set_seed
    from .train import build_model

    if args.config:
        cfg = _load(args)
    else:
        saved = Config.from_dict(read_meta(args.checkpoint)["config"]).validate()
        cfg = apply_overrides(saved, args.set)
    device = resolve_device(cfg.train.device)
    set_seed(cfg.train.seed)
    kind = read_meta(args.checkpoint)["kind"]
    if kind == "moe":
        from .moe import load_moe_checkpoint
        model, meta = load_moe_checkpoint(args.checkpoint)
    elif kind == "expanded":
        from .structural import load_expanded_checkpoint
        model, meta = load_expanded_checkpoint(args.checkpoint)
    else:
        model = build_model(cfg)
        meta, _ = load_into_model_simple(args.checkpoint, model)
    model.to(device)
    cfg_ckpt = Config.from_dict(meta["config"])
    if (
        cfg_ckpt.model != cfg.model
        or cfg_ckpt.memory != cfg.memory
        or cfg_ckpt.hippocampus != cfg.hippocampus
        or cfg_ckpt.fast_weights != cfg.fast_weights
        or cfg_ckpt.data.source != cfg.data.source
        or (kind == "moe" and (
            not cfg.moe.enabled or cfg.moe.depths != cfg_ckpt.moe.depths
            or cfg.moe.router != cfg_ckpt.moe.router
            or cfg.moe.router_d_h != cfg_ckpt.moe.router_d_h
            or cfg.moe.router_n_assoc != cfg_ckpt.moe.router_n_assoc
        ))
        or (kind == "expanded" and not cfg.structural.enabled)
    ):
        raise SystemExit(
            "checkpoint architecture or data source does not match the evaluation config"
        )

    if cfg.data.source == "local_bytes":
        torch.set_num_threads(1)
        from .text_stream import text_eval
        val = text_eval(model, meta, args.files)
    elif cfg.data.source == "tinystories":
        data = load_prepared(cfg, args.root, verify=True, log=print)
        if meta.get("data_fingerprint") and data.fingerprint != meta["data_fingerprint"]:
            raise ValueError("prepared data fingerprint differs from checkpoint")
        settings = cfg.moe if kind == "moe" else cfg.structural if kind == "expanded" else cfg.train
        val = evaluate_language_model(
            model,
            data.valid_tokens,
            data.valid_token_bytes,
            seq_len=settings.seq_len,
            batch_size=settings.batch_size,
            n_windows=cfg.data.eval_windows if settings is cfg.train else settings.eval_windows,
            device=device,
        )
    elif cfg.data.source == "synthetic":
        val = evaluate_synthetic(
            model,
            cfg.data,
            n_samples=cfg.data.synthetic_eval_samples,
            batch_size=max(cfg.train.batch_size, 256),
            device=device,
        )
    elif cfg.data.source == "multidomain":
        val = evaluate_multidomain(
            model, cfg.data, n_samples=cfg.data.multidomain_eval_samples,
            batch_size=max(cfg.train.batch_size, 256), device=device,
        )
    elif cfg.data.source == "episodic":
        val = evaluate_episodic(
            model,
            cfg.data,
            n_streams=cfg.data.episodic_eval_streams,
            n_pairs=int(cfg.data.episodic_pairs),
            batch_size=min(128, max(1, cfg.train.batch_size)),
            device=device,
        )
    else:
        sessions = make_sessions(cfg.data)
        per_session = evaluate_sessions(model, sessions, device)
        val = {
            "sessions": [
                {"session": s.index, **r} for s, r in zip(sessions, per_session)
            ],
            "average_accuracy": sum(r["accuracy"] for r in per_session) / len(per_session),
        }
    out = {"checkpoint": str(args.checkpoint), "step": meta["step"], "kind": meta["kind"], "metrics": val}
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def load_into_model_simple(path, model):
    from .checkpoint import load_into_model

    meta, train_state = load_into_model(path, model, restore_rng=False)
    return meta, train_state


def cmd_inspect(args) -> int:
    path = Path(args.checkpoint)
    meta = verify_checkpoint(path) if args.verify else read_meta(path)
    print(json.dumps(meta, indent=2, sort_keys=True))
    return 0


def cmd_probe(args) -> int:
    from .bench import probe

    cfg = _load(args)
    result = probe(cfg, device=args.device, warmup=args.warmup, iters=args.iters, root=args.root)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def cmd_text(args) -> int:
    import torch

    from .text_stream import run

    torch.set_num_threads(1)
    result = run(args.files, args.out, seed=args.seed, cycles=args.cycles, steps=args.steps,
                 capacity=args.capacity, experts=args.experts, router=args.router,
                 tolerance=args.tolerance, resume=args.resume, seq_len=args.seq_len,
                 d_model=args.d_model, routing_mode=args.routing_mode)
    print(json.dumps({"mean_bpb": result["mean_bpb"], "forgetting_bpb": result["forgetting_bpb"],
                      "cycles": len(result["history"]), "checkpoint": str(args.out / "last"),
                      "experts": len(result["specialization"]["expert_order"])}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m neurogenesis", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser, with_root: bool = True, required: bool = True) -> None:
        p.add_argument("--config", required=required, help="path to a YAML config")
        p.add_argument(
            "--set",
            action="append",
            default=[],
            metavar="KEY=VALUE",
            help="override a config value, e.g. --set train.seed=1 (repeatable)",
        )
        if with_root:
            p.add_argument("--root", default=None, help="artifacts root (default: ./artifacts)")

    p = sub.add_parser("prepare", help="download and tokenise TinyStories (fingerprinted)")
    add_common(p)
    p.add_argument("--force", action="store_true", help="rebuild even if a matching prepared copy exists")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("train", help="train a baseline, memory-layer or hippocampal model")
    add_common(p)
    p.add_argument("--run-dir", required=True, help="directory for run.json, metrics.jsonl, checkpoints")
    p.add_argument("--init-from", default=None, help="baseline anchor checkpoint (for train.mode=memory|hippocampus)")
    p.add_argument("--resume", default=None, help="resume from a checkpoint directory")
    p.add_argument(
        "--stop-at",
        type=int,
        default=None,
        help="stop after this many completed steps (interruption testing; schedule unchanged)",
    )
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval", help="evaluate a trusted checkpoint using its saved config by default")
    add_common(p, required=False)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--files", nargs="+", help="original ordered files for a text checkpoint")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("inspect", help="print checkpoint metadata (and verify checksums with --verify)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--verify", action="store_true")
    p.set_defaults(func=cmd_inspect, root=None, set=[])

    p = sub.add_parser("probe", help="measure parameters, step time and throughput")
    add_common(p)
    p.add_argument("--device", default=None, help="override train.device")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=8)
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("text", help="continual next-byte prediction on local UTF-8 files")
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cycles", type=int, help="default: one cycle per file")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=32, help="updates per candidate and anchor")
    p.add_argument("--capacity", type=int, default=64, help="total replay windows per cycle")
    p.add_argument("--experts", type=int, default=3, help="maximum number of experts")
    p.add_argument("--router", choices=("hippocampal", "mlp"), default="hippocampal")
    p.add_argument("--routing-mode", choices=("joint", "gate-first"), default="joint")
    p.add_argument("--seq-len", type=int, default=32, help="byte window length")
    p.add_argument("--d-model", type=int, default=32, help="cortex hidden dimension")
    p.add_argument("--tolerance", type=float, default=0.02, help="allowed validation BPB increase")
    p.add_argument("--resume", action="store_true", help="continue a trusted local checkpoint")
    p.set_defaults(func=cmd_text)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

"""Command-line interface: python -m neurogenesis <prepare|train|eval|probe>."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .checkpoint import load_checkpoint, read_meta, verify_checkpoint
from .config import Config, apply_overrides, load_config


def _load(args) -> Config:
    cfg = load_config(args.config)
    return apply_overrides(cfg, getattr(args, "set", None))


def cmd_prepare(args) -> int:
    from .data.prepare import prepare_tinystories

    cfg = _load(args)
    if cfg.data.source != "tinystories":
        print("data.source is 'synthetic'; nothing to prepare.")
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
    from .eval import evaluate_episodic, evaluate_language_model, evaluate_synthetic
    from .learning_eval import evaluate_sessions
    from .seeding import resolve_device, set_seed
    from .train import build_model

    cfg = _load(args)
    device = resolve_device(cfg.train.device)
    set_seed(cfg.train.seed)
    model = build_model(cfg, device)
    meta, _ = load_into_model_simple(args.checkpoint, model)
    cfg_ckpt = Config.from_dict(meta["config"])
    if (
        cfg_ckpt.model != cfg.model
        or cfg_ckpt.memory != cfg.memory
        or cfg_ckpt.hippocampus != cfg.hippocampus
        or cfg_ckpt.fast_weights != cfg.fast_weights
    ):
        raise SystemExit(
            "checkpoint model/memory/hippocampus/fast_weights config does not match the evaluation config"
        )

    if cfg.data.source == "tinystories":
        data = load_prepared(cfg, args.root, verify=True, log=print)
        val = evaluate_language_model(
            model,
            data.valid_tokens,
            data.valid_token_bytes,
            seq_len=cfg.train.seq_len,
            batch_size=cfg.train.batch_size,
            n_windows=cfg.data.eval_windows,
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m neurogenesis", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser, with_root: bool = True) -> None:
        p.add_argument("--config", required=True, help="path to a YAML config")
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

    p = sub.add_parser("eval", help="evaluate a checkpoint")
    add_common(p)
    p.add_argument("--checkpoint", required=True)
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

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from neurogenesis.checkpoint import load_checkpoint, read_meta
from neurogenesis.config import Config
from neurogenesis.eval import evaluate_synthetic
from neurogenesis.train import train

QUIET = lambda *args, **kwargs: None  # noqa: E731


def make_cfg(
    *,
    steps: int = 6,
    eval_every: int = 2,
    save_every: int = 2,
    log_every: int = 2,
    seed: int = 0,
    memory: bool = False,
    mode: str = "full",
    warmup_steps: int = 1,
) -> Config:
    return Config.from_dict(
        {
            "model": {
                "vocab_size": 18,
                "d_model": 32,
                "n_layers": 2,
                "n_heads": 4,
                "d_ff": 64,
                "max_seq_len": 16,
                "tie_weights": True,
            },
            "memory": {"enabled": memory, "depths": [1], "n_slots": 8, "d_mem": 16, "gate_init": 0.0},
            "data": {
                "source": "synthetic",
                "synthetic_keys": 8,
                "synthetic_pairs": 3,
                "synthetic_eval_samples": 64,
            },
            "train": {
                "mode": mode,
                "steps": steps,
                "batch_size": 8,
                "seq_len": 8,
                "lr": 0.003,
                "warmup_steps": warmup_steps,
                "min_lr_ratio": 0.1,
                "weight_decay": 0.05,
                "grad_clip": 1.0,
                "eval_every": eval_every,
                "log_every": log_every,
                "save_every": save_every,
                "seed": seed,
                "device": "cpu",
                "deterministic": True,
            },
        }
    ).validate()


class TestTrainEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ng-train-test-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))

    def test_baseline_training_writes_run_artifacts_and_checkpoint(self):
        cfg = make_cfg(steps=4, eval_every=2, save_every=2, log_every=2)
        run = self.tmp / "run"
        summary = train(cfg, run, log=QUIET)
        self.assertEqual(summary["steps_completed"], 4)
        self.assertEqual(summary["tokens_seen"], 4 * 8 * 8)
        self.assertEqual(summary["kind"], "baseline")
        self.assertEqual(summary["trainable"], "all")
        self.assertIsNotNone(summary["last_eval"])
        for name in ("run.json", "metrics.jsonl", "summary.json"):
            self.assertTrue((run / name).is_file(), name)
        ckpt = run / "checkpoints" / "last"
        meta = read_meta(ckpt)
        self.assertEqual(meta["kind"], "baseline")
        self.assertEqual(meta["step"], 4)
        self.assertEqual(meta["trainable"], "all")
        lines = (run / "metrics.jsonl").read_text().strip().splitlines()
        self.assertGreaterEqual(len(lines), 2)
        json.loads(lines[-1])
        # checkpoint reproduces the reported evaluation exactly
        payload = load_checkpoint(ckpt)
        from neurogenesis.train import build_model

        model = build_model(cfg)
        model.load_state_dict(payload["state_dict"], strict=True)
        ev = evaluate_synthetic(model, cfg.data, n_samples=64, batch_size=64, device=torch.device("cpu"))
        self.assertEqual(ev, summary["last_eval"]["synthetic_eval"])

    def test_uninterrupted_and_resumed_runs_match_exactly(self):
        cfg = make_cfg(steps=6, eval_every=2, save_every=2, log_every=2, warmup_steps=2)
        full = train(cfg, self.tmp / "full", log=QUIET)

        partial = train(cfg, self.tmp / "partial", stop_at=2, log=QUIET)
        self.assertEqual(partial["steps_completed"], 2)
        self.assertEqual(read_meta(self.tmp / "partial" / "checkpoints" / "last")["step"], 2)

        resumed = train(
            cfg, self.tmp / "resumed", resume=self.tmp / "partial" / "checkpoints" / "last", log=QUIET
        )
        self.assertEqual(resumed["steps_completed"], 6)
        self.assertEqual(resumed["tokens_seen"], full["tokens_seen"])
        self.assertEqual(resumed["last_eval"]["synthetic_eval"], full["last_eval"]["synthetic_eval"])
        self.assertEqual(resumed["last_eval"]["train_loss"], full["last_eval"]["train_loss"])

        a = load_checkpoint(self.tmp / "full" / "checkpoints" / "last")
        b = load_checkpoint(self.tmp / "resumed" / "checkpoints" / "last")
        self.assertEqual(set(a["state_dict"]), set(b["state_dict"]))
        for key in a["state_dict"]:
            self.assertTrue(torch.equal(a["state_dict"][key], b["state_dict"][key]), key)
        # optimizer state matches too
        for k in a["train_state"]["optimizer"]["state"]:
            for name in ("exp_avg", "exp_avg_sq"):
                self.assertTrue(
                    torch.equal(
                        a["train_state"]["optimizer"]["state"][k][name],
                        b["train_state"]["optimizer"]["state"][k][name],
                    )
                )

    def test_same_seed_runs_are_bitwise_identical(self):
        cfg = make_cfg(steps=4, eval_every=2, save_every=2, log_every=2)
        train(cfg, self.tmp / "a", log=QUIET)
        train(cfg, self.tmp / "b", log=QUIET)
        a = load_checkpoint(self.tmp / "a" / "checkpoints" / "last")
        b = load_checkpoint(self.tmp / "b" / "checkpoints" / "last")
        for key in a["state_dict"]:
            self.assertTrue(torch.equal(a["state_dict"][key], b["state_dict"][key]), key)
        metrics_a = json.loads((self.tmp / "a" / "metrics.jsonl").read_text().splitlines()[-1])
        metrics_b = json.loads((self.tmp / "b" / "metrics.jsonl").read_text().splitlines()[-1])
        self.assertEqual(metrics_a["synthetic_eval"], metrics_b["synthetic_eval"])
        self.assertEqual(metrics_a["train_loss"], metrics_b["train_loss"])

    def test_memory_run_from_anchor_keeps_cortex_intact(self):
        base_cfg = make_cfg(steps=3, eval_every=3, save_every=3, log_every=3, warmup_steps=1)
        anchor_run = self.tmp / "anchor"
        anchor = train(base_cfg, anchor_run, log=QUIET)
        anchor_ckpt = anchor_run / "checkpoints" / "last"
        anchor_payload = load_checkpoint(anchor_ckpt)

        mem_cfg = make_cfg(
            steps=3, eval_every=1, save_every=1, log_every=1, seed=5, memory=True, mode="memory", warmup_steps=1
        )
        mem_run = self.tmp / "memory"
        summary = train(mem_cfg, mem_run, init_from=anchor_ckpt, log=QUIET)
        self.assertEqual(summary["kind"], "plastic")
        self.assertEqual(summary["trainable"], "memory")
        self.assertTrue(summary["cortex_intact"])
        self.assertEqual(summary["params"]["trainable"], summary["params"]["memory"])
        self.assertGreater(summary["params"]["memory"], 0)
        gates = summary["final_gates"]
        self.assertTrue(gates)
        self.assertGreater(gates[0]["gate_abs_max"], 0.0)  # gate actually learned

        mem_payload = load_checkpoint(mem_run / "checkpoints" / "last")
        self.assertEqual(mem_payload["meta"]["kind"], "plastic")
        self.assertEqual(mem_payload["meta"]["trainable"], "memory")
        # cortex weights in the memory checkpoint equal the untouched anchor
        for key, value in anchor_payload["state_dict"].items():
            self.assertIn("cortex." + key, mem_payload["state_dict"])
            self.assertTrue(torch.equal(mem_payload["state_dict"]["cortex." + key], value), key)
        # the anchor checkpoint itself is unchanged
        self.assertEqual(load_checkpoint(anchor_ckpt)["meta"]["step"], anchor["steps_completed"])
        # memory parameters were updated
        self.assertTrue(any(k.startswith("memory.") for k in mem_payload["state_dict"]))

    def test_memory_mode_requires_anchor(self):
        cfg = make_cfg(memory=True, mode="memory")
        with self.assertRaises(ValueError):
            train(cfg, self.tmp / "bad", log=QUIET)

    def test_resume_rejects_incompatible_config(self):
        cfg = make_cfg(steps=4, eval_every=2, save_every=2, log_every=2)
        train(cfg, self.tmp / "src", stop_at=2, log=QUIET)
        ckpt = self.tmp / "src" / "checkpoints" / "last"
        other = make_cfg(steps=4, eval_every=2, save_every=2, log_every=2, seed=99)
        with self.assertRaises(ValueError) as ctx:
            train(other, self.tmp / "dst", resume=ckpt, log=QUIET)
        self.assertIn("not compatible", str(ctx.exception))

    def test_resume_rejects_tampered_checkpoint(self):
        cfg = make_cfg(steps=4, eval_every=2, save_every=2, log_every=2)
        train(cfg, self.tmp / "src2", stop_at=2, log=QUIET)
        ckpt = self.tmp / "src2" / "checkpoints" / "last"
        weights = ckpt / "model.safetensors"
        data = bytearray(weights.read_bytes())
        data[-1] ^= 0xFF
        weights.write_bytes(bytes(data))
        with self.assertRaises(ValueError):
            train(cfg, self.tmp / "dst2", resume=ckpt, log=QUIET)


if __name__ == "__main__":
    unittest.main()

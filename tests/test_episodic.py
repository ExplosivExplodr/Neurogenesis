import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from neurogenesis.checkpoint import load_checkpoint, read_meta
from neurogenesis.config import Config
from neurogenesis.data.episodic import episodic_spec, episodic_train_batch, sample_episodic_streams
from neurogenesis.eval import evaluate_episodic
from neurogenesis.model import HippocampalLM, TransformerLM
from neurogenesis.train import build_model, train

QUIET = lambda *args, **kwargs: None  # noqa: E731


def episodic_cfg(
    *,
    hippocampus: bool = True,
    mode: str = "full",
    steps: int = 6,
    eval_every: int = 3,
    save_every: int = 3,
    log_every: int = 3,
    seed: int = 0,
    warmup_steps: int = 1,
    **hippo_overrides,
) -> Config:
    hippo = {
        "enabled": hippocampus,
        "tap_depths": [0, 1],
        "d_h": 16,
        "n_slots": 8,
        "n_assoc": 8,
        "use_episodic": True,
        "use_associative": True,
        "gate_init": 0.0,
    }
    hippo.update(hippo_overrides)
    return Config.from_dict(
        {
            "model": {
                "vocab_size": 17,  # 8 keys + 8 values + query marker
                "d_model": 32,
                "n_layers": 2,
                "n_heads": 4,
                "d_ff": 64,
                "max_seq_len": 8,
                "tie_weights": True,
            },
            "memory": {"enabled": False},
            "hippocampus": hippo,
            "data": {
                "source": "episodic",
                "episodic_keys": 8,
                "episodic_values": 8,
                "episodic_pairs": 2,
                "episodic_eval_streams": 16,
            },
            "train": {
                "mode": mode,
                "steps": steps,
                "batch_size": 4,
                "seq_len": 2,
                "lr": 0.003,
                "warmup_steps": warmup_steps,
                "min_lr_ratio": 0.1,
                "weight_decay": 0.0,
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


class TestEpisodicData(unittest.TestCase):
    def setUp(self):
        self.cfg = episodic_cfg(hippocampus=False).data
        self.spec = episodic_spec(self.cfg)

    def test_spec(self):
        self.assertEqual(self.spec["n_keys"], 8)
        self.assertEqual(self.spec["n_values"], 8)
        self.assertEqual(self.spec["query_marker"], 16)
        self.assertEqual(self.spec["vocab_size"], 17)
        self.assertEqual(self.spec["seq_len"], 2)

    def test_stream_structure_and_answer_consistency(self):
        gen = torch.Generator().manual_seed(0)
        b, s, k, v = 32, 4, self.cfg.episodic_keys, self.cfg.episodic_values
        batch = sample_episodic_streams(self.cfg, b, s, gen)
        exp, qry, ans = batch["experiences"], batch["queries"], batch["answers"]
        self.assertEqual(tuple(exp.shape), (b * s, 2))
        self.assertEqual(tuple(qry.shape), (b * s, 2))
        self.assertEqual(tuple(ans.shape), (b * s,))
        marker = k + v
        for stream in range(b):
            pairs = exp[stream * s : (stream + 1) * s].tolist()
            keys = [p[0] for p in pairs]
            self.assertEqual(len(set(keys)), s)  # unique keys within a stream
            self.assertTrue(all(0 <= x < k for x in keys))
            mapping = {p[0]: p[1] for p in pairs}
            self.assertTrue(all(k <= p[1] < k + v for p in pairs))
            qs = qry[stream * s : (stream + 1) * s].tolist()
            answers = ans[stream * s : (stream + 1) * s].tolist()
            queried = [q[1] for q in qs]
            self.assertEqual(sorted(queried), sorted(keys))  # every pair queried once
            self.assertTrue(all(q[0] == marker for q in qs))
            for q_key, answer in zip(queried, answers):
                self.assertEqual(answer, mapping[q_key])

    def test_sampling_is_deterministic(self):
        a = sample_episodic_streams(self.cfg, 8, 2, torch.Generator().manual_seed(5))
        b = sample_episodic_streams(self.cfg, 8, 2, torch.Generator().manual_seed(5))
        c = sample_episodic_streams(self.cfg, 8, 2, torch.Generator().manual_seed(6))
        for key in ("experiences", "queries", "answers"):
            self.assertTrue(torch.equal(a[key], b[key]))
        self.assertFalse(torch.equal(a["answers"], c["answers"]))

    def test_train_batch_depends_only_on_seed_and_step(self):
        a = episodic_train_batch(self.cfg, 4, seed=1, step=7)
        b = episodic_train_batch(self.cfg, 4, seed=1, step=7)
        c = episodic_train_batch(self.cfg, 4, seed=1, step=8)
        self.assertTrue(torch.equal(a["queries"], b["queries"]))
        self.assertFalse(torch.equal(a["experiences"], c["experiences"]))

    def test_invalid_pair_count(self):
        with self.assertRaises(ValueError):
            sample_episodic_streams(self.cfg, 2, 9, torch.Generator().manual_seed(0))


class TestEpisodicEvaluation(unittest.TestCase):
    def test_evaluate_is_deterministic_and_clears_memory(self):
        cfg = episodic_cfg()
        model = build_model(cfg)
        a = evaluate_episodic(
            model, cfg.data, n_streams=12, n_pairs=2, batch_size=4, device=torch.device("cpu"), seed=3
        )
        b = evaluate_episodic(
            model, cfg.data, n_streams=12, n_pairs=2, batch_size=4, device=torch.device("cpu"), seed=3
        )
        self.assertEqual(a, b)
        self.assertEqual(a["streams"], 12)
        self.assertEqual(a["queries"], 24)
        self.assertTrue(0.0 <= a["accuracy"] <= 1.0)
        self.assertIsInstance(model, HippocampalLM)
        self.assertIsNone(model.hippocampus.episodic_state())

    def test_memory_control_validation_and_shuffle(self):
        cfg = episodic_cfg()
        model = build_model(cfg)
        with self.assertRaises(ValueError):
            evaluate_episodic(
                model, cfg.data, n_streams=4, n_pairs=2, batch_size=2,
                device=torch.device("cpu"), memory_control="bogus",
            )
        with self.assertRaises(ValueError):
            evaluate_episodic(
                model, cfg.data, n_streams=4, n_pairs=1, batch_size=2,
                device=torch.device("cpu"), memory_control="shuffle",
            )
        shuffled = evaluate_episodic(
            model, cfg.data, n_streams=8, n_pairs=2, batch_size=4,
            device=torch.device("cpu"), memory_control="shuffle",
        )
        clean = evaluate_episodic(
            model, cfg.data, n_streams=8, n_pairs=2, batch_size=4, device=torch.device("cpu")
        )
        self.assertEqual(shuffled["queries"], clean["queries"])

    def test_baseline_model_ignores_experiences(self):
        cfg = episodic_cfg(hippocampus=False)
        model = build_model(cfg)
        self.assertIsInstance(model, TransformerLM)
        r = evaluate_episodic(
            model, cfg.data, n_streams=8, n_pairs=2, batch_size=4, device=torch.device("cpu")
        )
        self.assertEqual(r["queries"], 16)


class TestEpisodicTraining(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ng-episodic-test-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))

    def test_baseline_and_hippocampus_training_runs(self):
        base_cfg = episodic_cfg(hippocampus=False)
        base_summary = train(base_cfg, self.tmp / "base", log=QUIET)
        self.assertEqual(base_summary["kind"], "baseline")
        self.assertEqual(base_summary["params"]["hippocampus"], 0)
        self.assertIn("episodic_eval", base_summary["last_eval"])

        cfg = episodic_cfg()
        summary = train(cfg, self.tmp / "hippo", log=QUIET)
        self.assertEqual(summary["kind"], "hippocampal")
        self.assertEqual(summary["params"]["trainable"], summary["params"]["total"])
        self.assertEqual(
            summary["params"]["total"],
            summary["params"]["cortex"] + summary["params"]["hippocampus"],
        )
        self.assertGreater(summary["params"]["hippocampus"], 0)
        self.assertIn("episodic_eval", summary["last_eval"])
        self.assertIn("hippocampus", summary["last_eval"])
        meta = read_meta(self.tmp / "hippo" / "checkpoints" / "last")
        self.assertEqual(meta["kind"], "hippocampal")
        self.assertEqual(meta["trainable"], "all")
        payload = load_checkpoint(self.tmp / "hippo" / "checkpoints" / "last")
        self.assertTrue(any(k.startswith("hippocampus.") for k in payload["state_dict"]))

    def test_hippocampus_training_is_reproducible_and_resumable(self):
        cfg = episodic_cfg(steps=6, warmup_steps=2)
        full = train(cfg, self.tmp / "full", log=QUIET)
        partial = train(cfg, self.tmp / "partial", stop_at=3, log=QUIET)
        self.assertEqual(partial["steps_completed"], 3)
        resumed = train(cfg, self.tmp / "resumed", resume=self.tmp / "partial" / "checkpoints" / "last", log=QUIET)
        self.assertEqual(resumed["steps_completed"], 6)
        self.assertEqual(resumed["last_eval"]["episodic_eval"], full["last_eval"]["episodic_eval"])
        self.assertEqual(resumed["last_eval"]["train_loss"], full["last_eval"]["train_loss"])

        a = load_checkpoint(self.tmp / "full" / "checkpoints" / "last")
        b = load_checkpoint(self.tmp / "resumed" / "checkpoints" / "last")
        self.assertEqual(set(a["state_dict"]), set(b["state_dict"]))
        for key in a["state_dict"]:
            self.assertTrue(torch.equal(a["state_dict"][key], b["state_dict"][key]), key)

    def test_frozen_cortex_hippocampus_mode(self):
        base_cfg = episodic_cfg(hippocampus=False, steps=3, eval_every=3, save_every=3, log_every=3)
        base_summary = train(base_cfg, self.tmp / "anchor", log=QUIET)
        anchor_path = self.tmp / "anchor" / "checkpoints" / "last"
        anchor_payload = load_checkpoint(anchor_path)

        cfg = episodic_cfg(mode="hippocampus", steps=4, eval_every=2, save_every=2, log_every=2, seed=5)
        summary = train(cfg, self.tmp / "hippo_frozen", init_from=anchor_path, log=QUIET)
        self.assertEqual(summary["kind"], "hippocampal")
        self.assertEqual(summary["trainable"], "hippocampus")
        self.assertTrue(summary["cortex_intact"])
        self.assertEqual(summary["params"]["trainable"], summary["params"]["hippocampus"])
        self.assertGreater(summary["hippocampus_stats"]["gate_abs_max"], 0.0)

        mem_payload = load_checkpoint(self.tmp / "hippo_frozen" / "checkpoints" / "last")
        self.assertEqual(mem_payload["meta"]["kind"], "hippocampal")
        self.assertEqual(mem_payload["meta"]["trainable"], "hippocampus")
        for key, value in anchor_payload["state_dict"].items():
            self.assertIn("cortex." + key, mem_payload["state_dict"])
            self.assertTrue(torch.equal(mem_payload["state_dict"]["cortex." + key], value), key)

    def test_hippocampus_mode_requires_anchor(self):
        cfg = episodic_cfg(mode="hippocampus")
        with self.assertRaises(ValueError):
            train(cfg, self.tmp / "bad", log=QUIET)

    def test_resume_rejects_changed_hippocampus_config(self):
        cfg = episodic_cfg(steps=4)
        train(cfg, self.tmp / "src", stop_at=2, log=QUIET)
        ckpt = self.tmp / "src" / "checkpoints" / "last"
        changed = episodic_cfg(steps=4, gate_init=0.05)
        with self.assertRaises(ValueError) as ctx:
            train(changed, self.tmp / "dst", resume=ckpt, log=QUIET)
        self.assertIn("hippocampus config differs", str(ctx.exception))

    def test_baseline_anchor_kind_rejected_for_hippocampus_anchor(self):
        # a hippocampal checkpoint cannot be used as an init_from anchor
        cfg = episodic_cfg(steps=3, eval_every=3, save_every=3, log_every=3)
        train(cfg, self.tmp / "hippo", log=QUIET)
        with self.assertRaises(ValueError):
            train(cfg, self.tmp / "again", init_from=self.tmp / "hippo" / "checkpoints" / "last", log=QUIET)


if __name__ == "__main__":
    unittest.main()

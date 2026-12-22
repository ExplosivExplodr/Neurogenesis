"""Small CPU regression tests for the continual MoE benchmark."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from neurogenesis.checkpoint import state_dict_digest
from neurogenesis.config import apply_overrides
from neurogenesis.model import TransformerLM
from neurogenesis.moe import load_moe_checkpoint
from scripts import run_phase6 as phase6


class TestPhase6(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.cfg = apply_overrides(phase6.experiment_config(7, "adaptive", 2), [
            "model.d_model=16", "model.n_layers=1", "model.d_ff=32",
            "moe.router_d_h=8", "moe.batch_size=4", "data.multidomain_eval_samples=8",
        ])
        torch.manual_seed(33)
        self.anchor = TransformerLM(self.cfg.model).state_dict()

    def stream(self, name, cycles=3, **options):
        return phase6.run_stream(self.cfg, self.anchor, self.path / name,
                                 mode="adaptive", cycles=cycles, **options)

    def test_gate_checks_peak_and_mean_and_finite_loss(self):
        before = {"old": dict(accuracy=0.89, loss=0.3), "new": dict(accuracy=0.4, loss=1.0)}
        after = {"old": dict(accuracy=0.87, loss=0.3), "new": dict(accuracy=0.7, loss=0.6)}

        def decision():
            return phase6.decide(before, after, {"old": 0.90}, "new", 0.01, 0.02)

        self.assertEqual(decision(), "regression:old")
        after["old"]["accuracy"] = 0.89
        self.assertEqual(decision(), "accepted")
        after["old"]["loss"] = 0.8
        self.assertEqual(decision(), "no_mean_gain")
        after["new"]["loss"] = 0.999
        self.assertEqual(decision(), "insufficient_gain")
        after["new"]["loss"] = float("nan")
        self.assertEqual(decision(), "nonfinite")

    def test_rejected_growth_keeps_previous_state_and_assignment(self):
        with patch.object(phase6, "decide", side_effect=["accepted", "reject", "accepted"]):
            result = self.stream("reject")
        first, rejected, last = result["history"]
        self.assertEqual(first["digest"], rejected["digest"])
        self.assertEqual(first["architecture"], rejected["architecture"])
        self.assertEqual(result["assigned"], {"recall": "e0", "repeat": "e1"})
        self.assertGreater(last["parameters"], first["parameters"])
        model, _ = load_moe_checkpoint(self.path / "reject" / "last")
        self.assertEqual(state_dict_digest(model), last["digest"])
        for k, v in model.cortex.state_dict().items():
            self.assertTrue(torch.equal(v, self.anchor[k]))

    def test_budget_blocks_growth(self):
        self.cfg.moe.max_experts = 1
        with patch.object(phase6, "decide", return_value="accepted"):
            result = self.stream("limited")
        self.assertEqual(result["summary"]["accepted"], 1)
        self.assertIn("max_experts", result["history"][1]["decision"])
        self.assertEqual(len({r["digest"] for r in result["history"]}), 1)

    def test_replay_and_validation_only_see_exposed_domains(self):
        self.assertNotEqual(phase6.VALIDATION_SEED, phase6.TEST_SEED)
        with patch.object(phase6, "train_router", wraps=phase6.train_router) as router:
            result = self.stream("stream")
        for i, row in enumerate(result["history"]):
            seen = self.cfg.data.multidomain_domains[:i + 1]
            self.assertEqual(router.call_args_list[i].kwargs["domains"], seen)
            self.assertEqual(list(row["validation_before"]), seen)

    def test_resume_matches_uninterrupted_even_after_growth(self):
        with patch.object(phase6, "decide", return_value="accepted"):
            full = self.stream("full", 4)
            self.stream("split", 3)
            resumed = self.stream("split", 4, resume=True)
        self.assertEqual(resumed, full)
        self.assertEqual(len(resumed["assigned"]), 3)
        with self.assertRaises(FileExistsError):
            self.stream("split", 4)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.stream("split", 4, resume=True, tolerance=0.20)
        with self.assertRaisesRegex(ValueError, "shorter"):
            self.stream("split", 3, resume=True)

    def test_forgetting_excludes_pre_exposure(self):
        history = [
            dict(test={d: {"accuracy": v} for d, v in row.items()},
                 parameters=1, decision="accepted")
            for row in [dict(a=0.9), dict(a=0.8, b=0.4), dict(a=0.7, b=0.6)]
        ]
        summary = phase6.summarize(history, ["a", "b"])
        self.assertAlmostEqual(summary["mean_forgetting"], 0.1)
        self.assertAlmostEqual(summary["final_accuracy"], 0.65)

    def test_frozen_router_and_shared_capacity_controls(self):
        with patch.object(phase6, "train_router", wraps=phase6.train_router) as router:
            with patch.object(phase6, "decide", return_value="accepted"):
                for mode in ("frozen", "shared"):
                    result = phase6.run_stream(self.cfg, self.anchor, self.path / mode,
                                               mode=mode, cycles=3)
                    if mode == "frozen":
                        router.assert_not_called()
                        self.assertEqual(len(set(result["assigned"].values())), 3)
                    else:
                        self.assertEqual(router.call_count, 3)
                        self.assertEqual(set(result["assigned"].values()), {"e0"})

    def test_checkpoint_corruption_is_rejected(self):
        self.stream("damaged")
        with (self.path / "damaged" / "last" / "model.safetensors").open("ab") as f:
            f.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            self.stream("damaged", 4, resume=True)


if __name__ == "__main__":
    unittest.main()

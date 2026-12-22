"""Cross-phase, persistence and stream tests. No downloads or accelerators needed."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from neurogenesis import text_stream as stream
from neurogenesis.bench import probe
from neurogenesis.checkpoint import load_checkpoint, save_checkpoint, state_dict_digest
from neurogenesis.cli import main
from neurogenesis.config import apply_overrides, load_config
from neurogenesis.consolidation import consolidate_sessions
from neurogenesis.data.lm import evalbatch_starts, sample_lm_batch
from neurogenesis.data.sessions import make_sessions
from neurogenesis.eval import evaluate_language_model, evaluate_multidomain
from neurogenesis.model import ExpandableLM, MoELM, TransformerLM, make_structural_module
from neurogenesis.moe import load_moe_checkpoint, save_moe_checkpoint
from neurogenesis.structural import save_expanded_checkpoint
from neurogenesis.train import train
from scripts import run_phase6 as phase6

ROOT = Path(__file__).resolve().parents[1]


def config(name, *overrides):
    return apply_overrides(load_config(ROOT / "configs" / f"{name}.yaml"), list(overrides))


def quiet(_):
    pass


class Integration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        torch.manual_seed(5)

    def cli(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main([str(arg) for arg in args]), 0)
        return json.loads(output.getvalue())

    def test_target_bytes_use_positions_and_skip_input_and_eos(self):
        class Uniform(torch.nn.Module):
            def forward(self, x):
                return torch.zeros(*x.shape, 16)

        # Four predictions at 4 bits each and 8 target bytes, across two batches.
        tokens = np.array([5, 15, 2, 15, 3], dtype=np.uint16)
        lengths = np.array([5, 3, 0, 3, 2], dtype=np.uint8)
        result = evaluate_language_model(Uniform(), tokens, lengths, seq_len=2,
                                         batch_size=1, n_windows=10, device=torch.device("cpu"))
        self.assertEqual(result["bytes"], 8)
        self.assertAlmostEqual(result["bpb"], 2.0, places=6)
        with self.assertRaises(ValueError):
            evaluate_language_model(Uniform(), tokens, lengths[:-1], seq_len=2,
                                    batch_size=1, n_windows=10, device=torch.device("cpu"))

    def test_exact_fit_and_last_lm_window(self):
        self.assertEqual(evalbatch_starts(5, 4, 3), [0])
        x, y = sample_lm_batch(np.arange(5), 1, 4, 0, 0)
        self.assertEqual(x.tolist(), [[0, 1, 2, 3]])
        self.assertEqual(y.tolist(), [[1, 2, 3, 4]])
        x, _ = sample_lm_batch(np.arange(6), 100, 4, 0, 0)
        self.assertEqual(set(x[:, 0].tolist()), {0, 1})

    def test_probes_honor_source_and_freezing(self):
        for name, kind in (("continual", "baseline"), ("moe_specialization", "moe"),
                           ("structure_synthetic", "expanded"), ("synthetic_memory", "plastic")):
            with self.subTest(name=name):
                cfg = config(name, "train.batch_size=2", "train.device=cpu")
                r = probe(cfg, warmup=0, iters=1, log=quiet)
                self.assertEqual((r["kind"], r["source"]), (kind, cfg.data.source))
                if cfg.train.mode == "memory":
                    self.assertEqual(r["params"]["memory"], r["params"]["trainable"])
                if kind == "moe":
                    self.assertGreater(r["params"]["experts"], 0)
        with self.assertRaises(ValueError):
            probe(config("continual"), iters=0)

    def test_restore_multidepth_moe_and_cli_eval(self):
        cfg = config("moe_specialization", "moe.depths=[-1,1]", "moe.initial_kinds=[adapter]",
                     "data.multidomain_eval_samples=8")
        model = MoELM(cfg.model, cfg.moe)
        model.add_expert("d1", "transformer_layer")
        save_moe_checkpoint(self.root / "moe", model, cfg, step=7)
        loaded, _ = load_moe_checkpoint(self.root / "moe")
        self.assertEqual(model.architecture(), loaded.architecture())
        self.assertEqual(state_dict_digest(model), state_dict_digest(loaded))
        result = self.cli("eval", "--checkpoint", self.root / "moe")
        self.assertEqual(set(result["metrics"]["per_domain"]), {"recall", "first", "repeat"})
        self.assertEqual(result["kind"], "moe")
        arch = loaded.architecture()
        arch["layers"]["d1"]["experts"][1]["id"] = "e0"
        with self.assertRaisesRegex(ValueError, "duplicate"):
            MoELM.from_architecture(cfg.model, cfg.moe, arch)

    def test_new_modules_inherit_dtype_and_eval_mode(self):
        cfg = config("moe_specialization")
        model = MoELM(cfg.model, cfg.moe).double().eval()
        eid = model.add_expert("d-1", "adapter")
        self.assertFalse(model.moe["d-1"].experts[eid].training)
        self.assertTrue(all(p.dtype == torch.float64 for p in model.parameters()))
        self.assertTrue(state_dict_digest(model.bfloat16()))

    def test_expanded_eval_and_invalid_stack(self):
        cfg = config("structure_synthetic", "data.synthetic_eval_samples=8")
        model = ExpandableLM(cfg.model, cfg.structural).eval()
        module = make_structural_module("adapter", cfg.model, cfg.structural)
        model.insert_module("m0", "adapter", module, 0)
        self.assertFalse(module.training)
        save_expanded_checkpoint(self.root / "expanded", model, cfg, step=2)
        result = self.cli("eval", "--checkpoint", self.root / "expanded")
        self.assertEqual(result["kind"], "expanded")
        self.assertEqual(result["metrics"]["samples"], 8)
        arch = model.architecture()
        arch["stack"].append("unknown")
        with self.assertRaisesRegex(ValueError, "unknown"):
            ExpandableLM.from_architecture(cfg.model, cfg.structural, arch)

    def test_invalid_sizes_raise_instead_of_looping(self):
        cfg = config("moe_specialization")
        with self.assertRaises(ValueError):
            evaluate_multidomain(MoELM(cfg.model, cfg.moe), cfg.data, n_samples=1,
                                 batch_size=0, device=torch.device("cpu"))
        for option in ["train.save_every=0", "continual.replay_capacity=-1",
                       "continual.replay_capacity=true", "data.synthetic_eval_samples=0"]:
            with self.assertRaises(ValueError):
                config("continual", option)

    def test_replay_uses_only_verified_observations_and_respects_cap(self):
        cfg = config("continual", "continual.method=replay", "continual.steps_per_session=2",
                     "continual.warmup_steps=0")
        signals = [[s.pairs[0], (s.pairs[1][0], -1)] for s in make_sessions(cfg.data)]
        for limit, expected in [(None, [0, 1, 2]), (1, [0, 1, 1]), (0, [0, 0, 0])]:
            cfg.continual.replay_capacity = limit
            result = consolidate_sessions(cfg, TransformerLM(cfg.model),
                                          signals_per_session=signals, log=quiet)
            self.assertEqual([r["replay_pairs"] for r in result.session_results], expected)
            self.assertTrue(all(r["rejected_signals"] == 1 for r in result.session_results))

    def test_existing_output_is_preserved(self):
        cfg = config("synthetic_baseline")
        marker = self.root / "metrics.jsonl"
        marker.write_text("keep me")
        with self.assertRaises(FileExistsError):
            train(cfg, self.root, log=quiet)
        with self.assertRaises(FileExistsError):
            save_checkpoint(self.root, model=TransformerLM(cfg.model), config=cfg,
                            kind="baseline", step=0, tokens_seen=0)
        self.assertEqual(marker.read_text(), "keep me")

    def test_frozen_resume_preserves_anchor_best_and_loss_window(self):
        opts = ["train.steps=6", "train.warmup_steps=0", "train.batch_size=2",
                "train.eval_every=3", "train.log_every=3", "train.save_every=2",
                "data.synthetic_eval_samples=8", "train.device=cpu"]
        cfg = config("synthetic_baseline", *opts)
        anchor = train(cfg, self.root / "base", log=quiet)["checkpoint"]
        memory = config("synthetic_memory", *opts, "train.seed=9", "train.mode=memory")
        full = train(memory, self.root / "full", init_from=anchor, log=quiet)
        part = train(memory, self.root / "part", init_from=anchor, stop_at=4, log=quiet)
        with self.assertRaises(ValueError):
            train(apply_overrides(memory, ["train.lr=0.09"]), self.root / "other",
                  resume=part["checkpoint"], log=quiet)
        resumed = train(memory, self.root / "part", resume=part["checkpoint"], log=quiet)
        self.assertTrue(resumed["cortex_intact"])
        self.assertEqual(resumed["best"], full["best"])
        self.assertEqual(resumed["last_eval"], full["last_eval"])
        keys = load_checkpoint(full["checkpoint"])["state_dict"]
        other = load_checkpoint(resumed["checkpoint"])["state_dict"]
        self.assertTrue(all(torch.equal(keys[k], other[k]) for k in keys))

    def test_scheduler_uses_separate_stream_and_covers_all_rules(self):
        cfg = phase6.experiment_config(2, "fixed", 1)
        history = [{"target": d} for d in cfg.data.multidomain_domains]
        scores = {"repeat": {"loss": 2.0}, "first": {"loss": 1.0}, "recall": {"loss": 0.5}}
        with patch.object(phase6, "evaluate", return_value=scores) as scoring:
            target, _ = phase6.choose_target(None, cfg, history, "loss")
        self.assertEqual(target, "repeat")
        self.assertEqual(scoring.call_args.args[-1], 900003)
        history.append({"target": target})
        with patch.object(phase6, "evaluate", return_value={"first": {"loss": 1},
                                                            "recall": {"loss": 0.5}}) as scoring:
            self.assertEqual(phase6.choose_target(None, cfg, history, "loss")[0], "first")
        self.assertEqual(scoring.call_args.args[2], ["recall", "first"])

    def test_fixed_capacity_across_rejection_and_resume(self):
        cfg = apply_overrides(phase6.experiment_config(1, "fixed_frozen", 1), [
            "moe.batch_size=2", "data.multidomain_eval_samples=4"])
        anchor = TransformerLM(cfg.model).state_dict()
        opts = dict(mode="fixed_frozen", policy="loss", validation_seed=65101, test_seed=65102)
        with redirect_stdout(io.StringIO()), patch.object(phase6, "train_router") as router:
            phase6.run_stream(cfg, anchor, self.root, cycles=3, **opts)
            result = phase6.run_stream(cfg, anchor, self.root, cycles=6, resume=True, **opts)
            router.assert_not_called()
        history = result["history"]
        self.assertEqual(len({row["parameters"] for row in history}), 1)
        self.assertTrue(all(len(r["architecture"]["layers"]["d-1"]["experts"]) == 3 for r in history))
        self.assertEqual({r["target"] for r in history[3:]}, set(cfg.data.multidomain_domains))

    def files(self):
        files = [self.root / f"{i}.txt" for i in range(2)]
        for i, f in enumerate(files):
            f.write_text(f"Local text {i}. Türkçe örnek. " * 22, encoding="utf-8")
        return files

    def test_text_split_replay_and_guard(self):
        files = self.files()
        docs = stream.documents(files)
        for doc, f in zip(docs, files):
            self.assertEqual(b"".join(x.tobytes() for x in (doc.train, doc.valid, doc.test)),
                             f.read_bytes())
        self.assertEqual(tuple(stream.replay_windows(docs, 3, 7).shape), (3, stream.LENGTH+1))
        self.assertIsNone(stream.replay_windows(docs, 0, 7))
        self.assertEqual(stream.passes([3, 4], [3.1, 2], [3, 4], 1, 0.02, 0.001), "regression:0")
        self.assertEqual(stream.passes([3], [float("nan")], [3], 0, 0.02, 0.001), "nonfinite")
        with self.assertRaises(ValueError):
            stream.documents(files * 2)

    def test_text_restart_reproduces_full_run_and_rejects_data_change(self):
        files = self.files()
        opts = dict(steps=2, experts=2, capacity=2)
        full = stream.run(files, self.root / "full", cycles=3, **opts)
        stream.run(files, self.root / "part", cycles=2, **opts)
        resumed = stream.run(files, self.root / "part", cycles=3, resume=True, **opts)
        self.assertEqual(resumed, full)
        report = self.cli("eval", "--checkpoint", self.root / "part/last", "--files", *files)
        self.assertAlmostEqual(report["metrics"]["mean_bpb"], full["mean_bpb"])
        files[0].write_text("changed text " * 40)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            stream.run(files, self.root / "part", cycles=4, resume=True, **opts)

    def test_rejected_text_updates_keep_live_weights(self):
        files = self.files()
        with patch.object(stream, "passes", return_value="reject"):
            result = stream.run(files, self.root / "reject", steps=1)
        self.assertEqual([row["action"] for row in result["history"]], ["keep", "keep"])
        self.assertEqual(len({row["digest"] for row in result["history"]}), 1)

    def test_partial_update_retries_without_training_twice(self):
        cfg = apply_overrides(phase6.experiment_config(0, "adaptive", 1),
                              ["moe.batch_size=2", "data.multidomain_eval_samples=4"])
        anchor = TransformerLM(cfg.model).state_dict()
        decisions = ["regression:recall", "accepted"] * 3
        with redirect_stdout(io.StringIO()), patch.object(phase6, "decide", side_effect=decisions), \
                patch.object(phase6, "train_expert", wraps=phase6.train_expert) as fitting:
            result = phase6.run_stream(cfg, anchor, self.root, mode="adaptive", cycles=3, backtrack=True)
        self.assertEqual(fitting.call_count, 3)
        self.assertTrue(all(r["attempts"][-1]["scale"] == 0.5 for r in result["history"]))
        with self.assertRaisesRegex(ValueError, "incompatible"):
            phase6.run_stream(cfg, anchor, self.root, mode="adaptive", cycles=4, resume=True)

    def test_evaluate_multidomain_baseline_and_frozen_probe(self):
        cfg = config("moe_multidomain_anchor", "data.multidomain_eval_samples=8")
        save_checkpoint(self.root / "base", model=TransformerLM(cfg.model), config=cfg,
                        kind="baseline", step=1, tokens_seen=0)
        result = self.cli("eval", "--checkpoint", self.root / "base")
        self.assertEqual(list(result["metrics"]["per_domain"]), ["recall"])
        frozen = config("synthetic_memory", "train.mode=memory", "train.batch_size=2")
        metrics = probe(frozen, warmup=0, iters=1, log=quiet)
        self.assertEqual(metrics["trainable"], "memory")
        self.assertEqual(metrics["params"]["memory"], metrics["params"]["trainable"])

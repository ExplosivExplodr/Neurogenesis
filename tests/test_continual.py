import unittest

import torch

from neurogenesis.config import Config
from neurogenesis.consolidation import (
    ContinualTrainer,
    METHODS,
    consolidate_sessions,
    uses_ewc,
    uses_l2sp,
    uses_replay,
    verify_signals,
)
from neurogenesis.data.sessions import (
    Session,
    make_sessions,
    sample_session_batch,
    sessions_fingerprint,
    sessions_spec,
)
from neurogenesis.learning_eval import continual_metrics, evaluate_session, evaluate_sessions
from neurogenesis.model import FastWeightLM
from neurogenesis.seeding import set_seed
from neurogenesis.train import build_model

QUIET = lambda *args, **kwargs: None  # noqa: E731


def continual_cfg(
    *,
    method: str = "plain",
    steps_per_session: int = 25,
    seed: int = 0,
    verify: bool = True,
    fast_weights: bool = False,
    **overrides,
) -> Config:
    fw = {"enabled": fast_weights, "depths": [-1], "d_k": 16, "decay_init": 0.95}
    continual = {
        "method": method,
        "steps_per_session": steps_per_session,
        "batch_size": 16,
        "lr": 0.01,
        "warmup_steps": 3,
        "min_lr_ratio": 0.1,
        "weight_decay": 0.0,
        "grad_clip": 1.0,
        "ewc_lambda": 10.0,
        "l2sp_lambda": 0.1,
        "fisher_decay": 0.5,
        "verify_signals": verify,
    }
    continual.update(overrides)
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
            "fast_weights": fw,
            "data": {
                "source": "sessions",
                "continual_keys": 8,
                "continual_values": 8,
                "continual_sessions": 2,
                "continual_pairs": 3,
                "continual_seed": 7,
            },
            "train": {"steps": 1, "warmup_steps": 0, "batch_size": 16, "seq_len": 2, "device": "cpu"},
            "continual": continual,
        }
    ).validate()


class TestSessionTask(unittest.TestCase):
    def setUp(self):
        self.cfg = continual_cfg().data
        self.sessions = make_sessions(self.cfg)

    def test_spec(self):
        spec = sessions_spec(self.cfg)
        self.assertEqual(spec["vocab_size"], 17)
        self.assertEqual(spec["query_marker"], 16)
        self.assertEqual(spec["n_sessions"], 2)
        self.assertEqual(spec["pairs_per_session"], 3)

    def test_sessions_have_disjoint_keys_and_valid_values(self):
        all_keys = []
        for s in self.sessions:
            self.assertEqual(len(s.pairs), 3)
            keys = [k for k, _ in s.pairs]
            self.assertEqual(len(set(keys)), 3)
            self.assertTrue(all(0 <= k < 8 for k in keys))
            self.assertTrue(all(8 <= v < 16 for _, v in s.pairs))
            all_keys.extend(keys)
        self.assertEqual(len(all_keys), len(set(all_keys)))  # disjoint across sessions
        for s in self.sessions:
            x, y = s.query_batch()
            self.assertEqual(tuple(x.shape), (3, 2))
            self.assertTrue(all(int(row[0]) == 16 for row in x))
            mapping = s.mapping()
            for row, target in zip(x, y):
                self.assertEqual(int(target), mapping[int(row[1])])

    def test_sessions_are_deterministic_and_seed_sensitive(self):
        a = make_sessions(self.cfg)
        b = make_sessions(self.cfg)
        self.assertEqual([s.pairs for s in a], [s.pairs for s in b])
        other = continual_cfg()
        other.data.continual_seed = 99
        self.cfg2 = other.data
        c = make_sessions(self.cfg2)
        self.assertNotEqual([s.pairs for s in a], [s.pairs for s in c])
        self.assertEqual(sessions_fingerprint(self.cfg), sessions_fingerprint(self.cfg))
        self.assertNotEqual(sessions_fingerprint(self.cfg), sessions_fingerprint(self.cfg2))

    def test_sample_batch_deterministic(self):
        a = sample_session_batch(self.sessions[:1], 8, torch.Generator().manual_seed(1))
        b = sample_session_batch(self.sessions[:1], 8, torch.Generator().manual_seed(1))
        c = sample_session_batch(self.sessions[:1], 8, torch.Generator().manual_seed(2))
        self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))
        self.assertFalse(torch.equal(a[1], c[1]))
        self.assertEqual(tuple(a[0].shape), (8, 2))

    def test_session_too_many_pairs(self):
        bad = continual_cfg().copy()
        bad.data.continual_sessions = 3
        bad.data.continual_pairs = 3  # 9 > 8 keys
        with self.assertRaises(ValueError):
            bad.validate()
        cfg = continual_cfg()
        cfg.data.continual_sessions = 3
        with self.assertRaises(ValueError):
            make_sessions(cfg.data)  # 3 * 3 = 9 > 8
        with self.assertRaises(ValueError):
            cfg.validate()


class TestLearningEvaluation(unittest.TestCase):
    def test_metrics_formulas(self):
        # 3 sessions; row t = accuracy on sessions 0..t after training through t
        history = [[1.0], [0.5, 1.0], [0.2, 0.4, 1.0]]
        m = continual_metrics(history, pre_accuracies=[0.0, 0.0, 0.0])
        self.assertEqual(m["sessions"], 3)
        self.assertEqual(m["learning"], [1.0, 1.0, 1.0])
        self.assertEqual(m["learning_gain"], [1.0, 1.0, 1.0])
        self.assertAlmostEqual(m["average_learning_gain"], 1.0)
        self.assertAlmostEqual(m["final_average_accuracy"], (0.2 + 0.4 + 1.0) / 3)
        # peaks: session 0 peak 1.0 -> forget 0.8; session 1 peak 1.0 -> forget 0.6
        self.assertAlmostEqual(m["avg_forgetting"], 0.7)
        self.assertAlmostEqual(m["max_forgetting"], 0.8)
        self.assertAlmostEqual(m["avg_retention"], (0.2 + 0.4) / 2)
        self.assertAlmostEqual(m["backward_transfer"], (0.2 - 1.0 + 0.4 - 1.0) / 2)

    def test_single_session_and_validation(self):
        m = continual_metrics([[1.0]])
        self.assertEqual(m["avg_forgetting"], 0.0)
        self.assertEqual(m["avg_retention"], 1.0)
        self.assertIsNone(m["learning_gain"])
        with self.assertRaises(ValueError):
            continual_metrics([])
        with self.assertRaises(ValueError):
            continual_metrics([[1.0], [1.0]])  # row 1 needs 2 entries
        with self.assertRaises(ValueError):
            continual_metrics([[1.0]], pre_accuracies=[0.0, 0.0])

    def test_evaluate_session_uses_slow_weights_only(self):
        cfg = continual_cfg()
        model = build_model(cfg)
        sessions = make_sessions(cfg.data)
        before = evaluate_session(model, sessions[0], torch.device("cpu"))
        self.assertEqual(before["pairs"], 3)
        self.assertTrue(0.0 <= before["accuracy"] <= 1.0)
        r = evaluate_sessions(model, sessions, torch.device("cpu"))
        self.assertEqual(len(r), 2)
        # evaluation leaves model in the same mode and does not create state in a plain cortex
        model.train()
        evaluate_session(model, sessions[0], torch.device("cpu"))
        self.assertTrue(model.training)


class TestSignalVerification(unittest.TestCase):
    def test_verification_accepts_only_verified_signals(self):
        session = Session(index=0, pairs=((1, 8), (2, 9), (3, 10)), marker=16)
        signals = [(1, 8), (2, 11), (3, 10), (5, 8), (1, 9)]  # 2 valid, 3 invalid/conflicting
        accepted, rejected = verify_signals(session, signals)
        self.assertEqual(accepted, [(1, 8), (3, 10)])
        self.assertEqual(rejected, [(2, 11), (5, 8), (1, 9)])
        with self.assertRaises(ValueError):
            verify_signals(session, [(1, 8, 9)])


class TestConsolidation(unittest.TestCase):
    def test_helpers(self):
        self.assertTrue(uses_ewc("ewc") and uses_ewc("ewc_replay"))
        self.assertTrue(uses_l2sp("l2sp") and uses_l2sp("l2sp_replay"))
        self.assertTrue(uses_replay("replay") and uses_replay("ewc_replay") and uses_replay("l2sp_replay"))
        self.assertFalse(uses_ewc("plain") or uses_l2sp("plain") or uses_replay("plain"))
        self.assertEqual(set(METHODS), {"plain", "ewc", "l2sp", "replay", "ewc_replay", "l2sp_replay"})

    def test_plain_run_structure_and_metric_consistency(self):
        cfg = continual_cfg(steps_per_session=30)
        set_seed(0)
        model = build_model(cfg)
        res = consolidate_sessions(cfg, model, log=QUIET)
        self.assertEqual(len(res.history), 2)
        self.assertEqual(len(res.history[0]), 1)
        self.assertEqual(len(res.history[1]), 2)
        self.assertEqual(res.metrics["history"], res.history)
        self.assertEqual(res.session_results[0]["rejected_signals"], 0)
        self.assertEqual(res.session_results[0]["accepted_signals"], 3)
        self.assertGreater(res.metrics["average_learning_gain"], 0.0)
        # final evaluation of the model matches the last history row
        final = [evaluate_session(model, s, torch.device("cpu"))["accuracy"] for s in make_sessions(cfg.data)]
        for a, b in zip(final, res.history[-1]):
            self.assertAlmostEqual(a, b, places=6)

    def test_ewc_and_l2sp_penalties_reduce_forgetting(self):
        cfg_plain = continual_cfg(method="plain", steps_per_session=60)
        cfg_ewc = continual_cfg(method="ewc", steps_per_session=60, ewc_lambda=50.0)
        cfg_l2 = continual_cfg(method="l2sp", steps_per_session=60, l2sp_lambda=5.0)
        res_plain = consolidate_sessions(cfg_plain, build_model(cfg_plain), log=QUIET)
        res_ewc = consolidate_sessions(cfg_ewc, build_model(cfg_ewc), log=QUIET)
        res_l2 = consolidate_sessions(cfg_l2, build_model(cfg_l2), log=QUIET)
        self.assertLessEqual(res_ewc.metrics["avg_forgetting"], res_plain.metrics["avg_forgetting"] + 1e-9)
        self.assertLessEqual(res_l2.metrics["avg_forgetting"], res_plain.metrics["avg_forgetting"] + 1e-9)
        self.assertGreaterEqual(res_ewc.metrics["final_average_accuracy"], res_plain.metrics["final_average_accuracy"] - 1e-9)
        self.assertGreaterEqual(res_l2.metrics["final_average_accuracy"], res_plain.metrics["final_average_accuracy"] - 1e-9)

    def test_replay_mixes_previous_sessions(self):
        cfg = continual_cfg(method="replay", steps_per_session=30)
        set_seed(1)
        res = consolidate_sessions(cfg, build_model(cfg), log=QUIET)
        self.assertEqual(res.session_results[0]["replay_pairs"], 0)
        self.assertEqual(res.session_results[1]["replay_pairs"], 3)
        self.assertGreater(res.metrics["final_average_accuracy"], 0.5)

    def test_disabled_verification_trains_on_unverified_signals(self):
        cfg = continual_cfg(verify=False, steps_per_session=20)
        signals = [
            [(k, v) for k, v in s.pairs]
            for s in make_sessions(cfg.data)
        ]
        res = consolidate_sessions(cfg, build_model(cfg), signals_per_session=signals, log=QUIET)
        self.assertEqual(res.session_results[0]["rejected_signals"], 0)
        # with verification ON, a wrong claim is rejected and not trained
        cfg_v = continual_cfg(verify=True, steps_per_session=20)
        bad = [[(k, v) for k, v in s.pairs] for s in make_sessions(cfg.data)]
        k0 = bad[0][0][0]
        bad[0][0] = (k0, bad[0][0][1] + 1 if bad[0][0][1] + 1 < 16 else 8)
        res_v = consolidate_sessions(cfg_v, build_model(cfg_v), signals_per_session=bad, log=QUIET)
        self.assertEqual(res_v.session_results[0]["rejected_signals"], 1)
        self.assertEqual(res_v.session_results[0]["accepted_signals"], 2)

    def test_all_signals_rejected_raises(self):
        cfg = continual_cfg(verify=True, steps_per_session=5)
        bad = [[(0, 0)]] * 2
        with self.assertRaises(ValueError):
            consolidate_sessions(cfg, build_model(cfg), signals_per_session=bad, log=QUIET)

    def test_ewc_run_into_fast_weight_model(self):
        cfg = continual_cfg(method="ewc", steps_per_session=20, fast_weights=True)
        set_seed(0)
        model = build_model(cfg)
        self.assertIsInstance(model, FastWeightLM)
        res = consolidate_sessions(cfg, model, log=QUIET)
        self.assertEqual(res.method, "ewc")
        self.assertGreater(res.session_results[0]["fisher_norm"], 0.0)

    def test_unknown_method_rejected(self):
        with self.assertRaises(ValueError):
            continual_cfg(method="magic")
        cfg = continual_cfg()
        with self.assertRaises(ValueError):
            ContinualTrainer(cfg, build_model(cfg), log=QUIET).run(method="magic")

    def test_runs_are_reproducible(self):
        cfg = continual_cfg(method="ewc", steps_per_session=20)
        a = consolidate_sessions(cfg, build_model(cfg), log=QUIET)
        b = consolidate_sessions(cfg, build_model(cfg), log=QUIET)
        self.assertEqual(a.history, b.history)
        self.assertEqual(a.metrics["final_accuracies"], b.metrics["final_accuracies"])

    def test_continual_config_validation(self):
        with self.assertRaises(ValueError):
            continual_cfg(method="bogus")
        with self.assertRaises(ValueError):
            continual_cfg(warmup_steps=100)  # > steps_per_session
        with self.assertRaises(ValueError):
            continual_cfg(ewc_lambda=-1.0)
        with self.assertRaises(ValueError):
            continual_cfg(fisher_decay=1.5)
        cfg = continual_cfg()
        cfg.data.source = "sessions"
        cfg.model.vocab_size = 18  # mismatch with keys+values+1
        with self.assertRaises(ValueError):
            cfg.validate()
        cfg = continual_cfg()
        cfg.train.seq_len = 3
        with self.assertRaises(ValueError):
            cfg.validate()


class TestSessionsTrainRejected(unittest.TestCase):
    def test_train_cli_path_rejects_sessions(self):
        from neurogenesis.train import train

        cfg = continual_cfg()
        with self.assertRaises(ValueError) as ctx:
            train(cfg, "/tmp/ng-never-created-sessions-run", log=QUIET)
        self.assertIn("consolidation", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

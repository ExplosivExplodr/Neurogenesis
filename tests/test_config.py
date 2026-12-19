import unittest
from pathlib import Path

from neurogenesis.config import Config, apply_overrides, load_config

ROOT = Path(__file__).resolve().parent.parent


class TestConfig(unittest.TestCase):
    def test_all_shipped_configs_load_and_validate(self):
        for name in (
            "tiny.yaml",
            "tiny_memory.yaml",
            "synthetic_baseline.yaml",
            "synthetic_memory.yaml",
            "small.yaml",
            "episodic_baseline.yaml",
            "episodic_hippocampus.yaml",
            "tiny_hippocampus.yaml",
        ):
            cfg = load_config(ROOT / "configs" / name)
            self.assertIsInstance(cfg, Config)

    def test_unknown_key_is_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            Config.from_dict({"model": {"d_modell": 32}})
        self.assertIn("d_modell", str(ctx.exception))

    def test_overrides_are_typed_and_validated(self):
        cfg = load_config(ROOT / "configs" / "tiny.yaml")
        cfg2 = apply_overrides(cfg, ["train.seed=3", "train.lr=0.001", "memory.enabled=true"])
        self.assertEqual(cfg2.train.seed, 3)
        self.assertAlmostEqual(cfg2.train.lr, 0.001)
        self.assertTrue(cfg2.memory.enabled)
        self.assertEqual(cfg.train.seed, 0)  # original untouched

    def test_invalid_configs_fail(self):
        base = load_config(ROOT / "configs" / "tiny.yaml")
        with self.assertRaises(ValueError):
            apply_overrides(base, ["train.seq_len=999"])  # > max_seq_len
        with self.assertRaises(ValueError):
            apply_overrides(base, ["train.mode=memory"])  # memory disabled
        with self.assertRaises(ValueError):
            apply_overrides(base, ["memory.enabled=true", "memory.depths=[9]"])
        with self.assertRaises(ValueError):
            apply_overrides(base, ["model.n_heads=3"])  # d_model not divisible
        with self.assertRaises(ValueError):
            apply_overrides(base, ["train.device=tpu"])
        with self.assertRaises(ValueError):
            apply_overrides(base, ["nonsense.key=1"])

    def test_hippocampus_and_episodic_validation(self):
        base = load_config(ROOT / "configs" / "episodic_hippocampus.yaml")
        with self.assertRaises(ValueError):
            apply_overrides(base, ["memory.enabled=true"])  # combined with hippocampus
        with self.assertRaises(ValueError):
            apply_overrides(base, ["hippocampus.tap_depths=[5]"])  # out of range
        with self.assertRaises(ValueError):
            apply_overrides(base, ["hippocampus.tap_depths=[0, 0]"])  # duplicates
        with self.assertRaises(ValueError):
            apply_overrides(base, ["hippocampus.use_associative=true", "hippocampus.n_assoc=0"])
        with self.assertRaises(ValueError):
            apply_overrides(base, ["model.vocab_size=34"])  # episodic vocab mismatch
        with self.assertRaises(ValueError):
            apply_overrides(base, ["data.episodic_pairs=20"])  # exceeds n_slots
        with self.assertRaises(ValueError):
            apply_overrides(base, ["train.seq_len=4"])  # episodic seq_len must be 2
        with self.assertRaises(ValueError):
            apply_overrides(load_config(ROOT / "configs" / "episodic_baseline.yaml"),
                            ["train.mode=hippocampus"])  # hippocampus not enabled
        # disabling episodic memory while keeping associative memory is valid
        ab = apply_overrides(base, ["hippocampus.use_episodic=false"])
        self.assertFalse(ab.hippocampus.use_episodic)
        # disabling both is rejected
        with self.assertRaises(ValueError):
            apply_overrides(base, ["hippocampus.use_episodic=false", "hippocampus.use_associative=false"])

    def test_round_trip(self):
        cfg = load_config(ROOT / "configs" / "synthetic_memory.yaml")
        self.assertEqual(Config.from_dict(cfg.to_dict()), cfg)


if __name__ == "__main__":
    unittest.main()

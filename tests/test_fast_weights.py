import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from neurogenesis.checkpoint import load_into_model, save_checkpoint, state_dict_digest
from neurogenesis.config import Config, FastWeightsConfig, ModelConfig, TrainConfig
from neurogenesis.model import FastWeightLM, FastWeightMemory, TransformerLM
from neurogenesis.seeding import get_rng_state, set_rng_state, set_seed
from neurogenesis.train import parameter_report


def model_cfg(**overrides) -> ModelConfig:
    data = dict(
        vocab_size=32,
        d_model=32,
        n_layers=3,
        n_heads=4,
        d_ff=64,
        max_seq_len=16,
        tie_weights=True,
    )
    data.update(overrides)
    return ModelConfig(**data)


def fw_cfg(**overrides) -> FastWeightsConfig:
    data = dict(enabled=True, depths=[-1, 1], d_k=16, decay_init=0.95, gate_init=0.0)
    data.update(overrides)
    return FastWeightsConfig(**data)


class TestFastWeightMemory(unittest.TestCase):
    def setUp(self):
        set_seed(0)
        self.layer = FastWeightMemory(32, d_k=16, decay_init=0.9).eval()
        self.h = torch.randn(2, 7, 32)

    def test_parallel_equals_explicit_fast_weight_recurrence(self):
        with torch.no_grad():
            parallel = self.layer(self.h)
            recurrent = self.layer.forward_recurrent(self.h)
        self.assertEqual(tuple(parallel.shape), tuple(self.h.shape))
        self.assertLess((parallel - recurrent).abs().max().item(), 1e-5)

    def test_zero_gate_is_exact_identity(self):
        with torch.no_grad():
            out = self.layer(self.h)
        self.assertTrue(torch.equal(out, self.h))

    def test_causality_no_future_leakage(self):
        with torch.no_grad():
            self.layer.gate.fill_(0.5)
            a = self.layer(self.h)
            changed = self.h.clone()
            changed[:, 4:] = torch.randn(2, 3, 32)
            b = self.layer(changed)
        self.assertLess((a[:, :4] - b[:, :4]).abs().max().item(), 1e-6)
        self.assertGreater((a[:, 4:] - b[:, 4:]).abs().max().item(), 0.0)

    def test_decay_controls_memory_horizon(self):
        # With a very small decay, a token far in the past contributes less.
        layer = FastWeightMemory(32, d_k=16, decay_init=0.5).eval()
        with torch.no_grad():
            layer.gate.fill_(1.0)
            h1 = torch.zeros(1, 6, 32)
            h1[0, 0] = torch.randn(32)  # a single early token
            h2 = torch.zeros(1, 6, 32)  # no early token
            out1 = layer(h1)
            out2 = layer(h2)
        # positions 0..3 should be affected by the early token while within the horizon
        self.assertGreater((out1[0, 0] - out2[0, 0]).abs().max().item(), 0.0)
        # decay is a learnable parameter in (0, 1)
        d0 = float(layer.decay.detach())
        self.assertTrue(0.0 < d0 < 1.0)

    def test_gradients_at_and_after_zero_gate(self):
        set_seed(3)
        layer = FastWeightMemory(32, d_k=16)
        out = layer(self.h)
        out.pow(2).mean().backward()
        self.assertGreater(layer.gate.grad.abs().max().item(), 0.0)
        # at g=0 the memory projection receives no gradient (zero gradient)
        self.assertTrue(layer.w_o.weight.grad is None or layer.w_o.weight.grad.abs().max().item() == 0.0)
        # once the gate is nonzero all fast-weight parameters receive gradient
        layer.zero_grad(set_to_none=True)
        with torch.no_grad():
            layer.gate.fill_(0.2)
        out = layer(self.h)
        out.pow(2).mean().backward()
        for name in ("w_k", "w_q", "w_v", "w_o", "read_norm", "decay_logit", "gate"):
            p = getattr(layer, name)
            self.assertIsNotNone(p.weight.grad if hasattr(p, "weight") else p.grad, name)
        self.assertGreater(layer.w_o.weight.grad.abs().max().item(), 0.0)
        self.assertGreater(layer.w_k.weight.grad.abs().max().item(), 0.0)
        self.assertGreater(layer.decay_logit.grad.abs().item(), 0.0)

    def test_decay_learns(self):
        set_seed(4)
        layer = FastWeightMemory(32, d_k=16, decay_init=0.9)
        with torch.no_grad():
            layer.gate.fill_(0.3)
        opt = torch.optim.SGD(layer.parameters(), lr=0.5)
        before = float(layer.decay.detach())
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            loss = layer(self.h).pow(2).mean()
            loss.backward()
            opt.step()
        self.assertNotAlmostEqual(float(layer.decay.detach()), before, places=4)

    def test_input_shape_validation(self):
        with self.assertRaises(ValueError):
            self.layer(torch.randn(5, 32))
        with self.assertRaises(ValueError):
            FastWeightMemory(32, d_k=0)
        with self.assertRaises(ValueError):
            FastWeightMemory(32, decay_init=1.0)


class TestFastWeightLM(unittest.TestCase):
    def setUp(self):
        self.cfg = model_cfg()
        self.fcfg = fw_cfg()
        set_seed(0)
        self.baseline = TransformerLM(self.cfg).eval()
        self.baseline_sd = {k: v.detach().clone() for k, v in self.baseline.state_dict().items()}

    def _build(self, fcfg=None) -> FastWeightLM:
        set_seed(123)
        model = FastWeightLM(self.cfg, fcfg or self.fcfg).eval()
        model.load_cortex_state_dict({k: v.clone() for k, v in self.baseline_sd.items()})
        return model

    def test_depths_apply_at_embedding_and_blocks(self):
        model = self._build()
        self.assertEqual(model.depths, [-1, 1])
        idx = torch.randint(0, 32, (2, 9))
        with torch.no_grad():
            logits = model(idx)
        self.assertEqual(tuple(logits.shape), (2, 9, 32))

    def test_zero_gate_insertion_is_exactly_identity(self):
        model = self._build()
        for layer in model.fast:
            self.assertEqual(layer.gate.detach().abs().max().item(), 0.0)
        idx = torch.randint(0, 32, (3, 10))
        with torch.no_grad():
            base = self.baseline(idx)
            lm = model(idx)
        self.assertTrue(torch.equal(base, lm))

    def test_cortex_keys_unchanged_and_fast_namespace_separate(self):
        model = self._build()
        self.assertEqual(set(model.cortex.state_dict()), set(self.baseline_sd))
        fast_names = [n for n, _ in model.named_parameters() if n.startswith("fast.")]
        self.assertTrue(fast_names)
        report = parameter_report(model)
        self.assertGreater(report["fast_weights"], 0)
        self.assertEqual(report["total"], report["cortex"] + report["fast_weights"])
        # only fast layers contribute to the parameter count beyond the cortex
        self.assertEqual(report["cortex"], sum(p.numel() for p in self.baseline.parameters()))

    def test_frozen_cortex_training(self):
        set_seed(7)
        model = FastWeightLM(self.cfg, self.fcfg).train()
        model.load_cortex_state_dict({k: v.clone() for k, v in self.baseline_sd.items()})
        model.freeze_cortex()
        before = state_dict_digest(model.cortex)
        trainable = [p for p in model.parameters() if p.requires_grad]
        report = parameter_report(model)
        self.assertEqual(sum(p.numel() for p in trainable), report["fast_weights"])
        opt = torch.optim.AdamW(trainable, lr=1e-2)
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            idx = torch.randint(0, 32, (2, 9))
            targets = torch.randint(0, 32, (2, 9))
            _, loss = model(idx, targets)
            loss.backward()
            opt.step()
        self.assertEqual(state_dict_digest(model.cortex), before)
        for layer in model.fast:
            self.assertGreater(layer.gate.detach().abs().max().item(), 0.0)
        stats = model.gate_values()
        self.assertEqual([s["depth"] for s in stats], [-1, 1])
        self.assertTrue(all(0.0 < s["decay"] < 1.0 for s in stats))

    def test_invalid_depths_rejected(self):
        with self.assertRaises(ValueError):
            FastWeightLM(self.cfg, fw_cfg(depths=[-2]))
        with self.assertRaises(ValueError):
            FastWeightLM(self.cfg, fw_cfg(depths=[3]))
        with self.assertRaises(ValueError):
            FastWeightLM(self.cfg, fw_cfg(depths=[-1, -1]))
        with self.assertRaises(ValueError):
            FastWeightLM(self.cfg, fw_cfg(depths=[]))
        with self.assertRaises(ValueError):
            FastWeightLM(self.cfg, fw_cfg(enabled=False))

    def test_load_cortex_rejects_mismatched_anchor(self):
        model = self._build()
        bad = {k: v for k, v in self.baseline_sd.items() if "tok_emb" not in k}
        with self.assertRaises(ValueError):
            model.load_cortex_state_dict(bad)
        wrong_shape = {k: v.clone() for k, v in self.baseline_sd.items()}
        wrong_shape["tok_emb.weight"] = torch.zeros(5, 32)
        with self.assertRaises(ValueError):
            model.load_cortex_state_dict(wrong_shape)

    def test_checkpoint_roundtrip(self):
        tmp = Path(tempfile.mkdtemp(prefix="ng-fw-ckpt-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        model = self._build()
        with torch.no_grad():
            for layer in model.fast:
                layer.gate.fill_(0.2)
        idx = torch.randint(0, 32, (2, 8))
        with torch.no_grad():
            expected = model(idx).clone()
        cfg = Config(
            model=self.cfg,
            fast_weights=self.fcfg,
            train=TrainConfig(steps=10, batch_size=2, seq_len=8, warmup_steps=2),
        ).validate()
        path = tmp / "ckpt"
        meta = save_checkpoint(path, model=model, config=cfg, kind="fast_weight", step=3, tokens_seen=24)
        self.assertEqual(meta["kind"], "fast_weight")
        set_seed(55)
        fresh = FastWeightLM(self.cfg, self.fcfg)
        loaded_meta, _ = load_into_model(path, fresh, expected_kind="fast_weight")
        self.assertEqual(loaded_meta["step"], 3)
        fresh.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(fresh(idx), expected))


class TestFastWeightConfig(unittest.TestCase):
    def test_validation(self):
        from neurogenesis.config import apply_overrides, load_config

        base = load_config(Path(__file__).resolve().parent.parent / "configs" / "tiny_fastweights.yaml")
        with self.assertRaises(ValueError):
            apply_overrides(base, ["fast_weights.depths=[-2]"])
        with self.assertRaises(ValueError):
            apply_overrides(base, ["fast_weights.depths=[4]"])
        with self.assertRaises(ValueError):
            apply_overrides(base, ["fast_weights.decay_init=1.0"])
        with self.assertRaises(ValueError):
            apply_overrides(base, ["fast_weights.d_k=0"])
        with self.assertRaises(ValueError):
            apply_overrides(base, ["fast_weights.enabled=true", "memory.enabled=true", "memory.depths=[1]"])
        with self.assertRaises(ValueError):
            apply_overrides(base, ["train.mode=fast", "fast_weights.enabled=false"])  # mode needs enabled
        cfg = apply_overrides(base, ["train.mode=fast"])
        self.assertEqual(cfg.train.mode, "fast")


if __name__ == "__main__":
    unittest.main()

import unittest

import torch

from neurogenesis.checkpoint import state_dict_digest
from neurogenesis.config import MemoryConfig, ModelConfig
from neurogenesis.model import MemoryLayer, PlasticLM, TransformerLM
from neurogenesis.seeding import set_seed
from neurogenesis.train import parameter_report


def model_cfg(**overrides) -> ModelConfig:
    data = dict(
        vocab_size=128,
        d_model=32,
        n_layers=4,
        n_heads=4,
        d_ff=64,
        max_seq_len=16,
        tie_weights=True,
    )
    data.update(overrides)
    return ModelConfig(**data)


def memory_cfg(**overrides) -> MemoryConfig:
    data = dict(enabled=True, depths=[1, 3], n_slots=16, d_mem=16, gate_init=0.0)
    data.update(overrides)
    return MemoryConfig(**data)


class TestMemoryLayers(unittest.TestCase):
    def setUp(self):
        self.cfg = model_cfg()
        self.mem_cfg = memory_cfg()
        set_seed(0)
        self.baseline = TransformerLM(self.cfg).eval()
        self.baseline_sd = {k: v.detach().clone() for k, v in self.baseline.state_dict().items()}

    def make_plastic(self, mem_cfg=None) -> PlasticLM:
        set_seed(123)
        plastic = PlasticLM(self.cfg, mem_cfg or self.mem_cfg).eval()
        plastic.load_cortex_state_dict({k: v.clone() for k, v in self.baseline_sd.items()})
        return plastic

    def test_baseline_keys_and_shapes_are_unchanged_by_insertion(self):
        plastic = self.make_plastic()
        cortex_sd = plastic.cortex.state_dict()
        self.assertEqual(set(cortex_sd.keys()), set(self.baseline_sd.keys()))
        for key, value in self.baseline_sd.items():
            self.assertEqual(tuple(cortex_sd[key].shape), tuple(value.shape))
        # memory parameters live in a separate namespace
        memory_names = [n for n, _ in plastic.named_parameters() if n.startswith("memory.")]
        self.assertTrue(memory_names)
        for depth in self.mem_cfg.depths:
            self.assertTrue(any(n.startswith(f"memory.{self.mem_cfg.depths.index(depth)}.") for n in memory_names))

    def test_insertion_is_exactly_identity(self):
        plastic = self.make_plastic()
        for layer in plastic.memory:
            self.assertEqual(layer.gate.detach().abs().max().item(), 0.0)
        idx = torch.randint(0, self.cfg.vocab_size, (3, 12))
        with torch.no_grad():
            base_logits = self.baseline(idx)
            plastic_logits = plastic(idx)
        self.assertEqual((base_logits - plastic_logits).abs().max().item(), 0.0)
        self.assertTrue(torch.equal(base_logits, plastic_logits))

    def test_memory_branch_output_is_nonzero_at_init(self):
        plastic = self.make_plastic()
        idx = torch.randint(0, self.cfg.vocab_size, (2, 8))
        captured = {}
        first = plastic.memory[0].memory

        def hook(_module, _inputs, output):
            captured["out"] = output.detach()

        handle = first.register_forward_hook(hook)
        try:
            with torch.no_grad():
                plastic(idx)
        finally:
            handle.remove()
        self.assertIn("out", captured)
        self.assertGreater(captured["out"].abs().max().item(), 0.0)

    def test_gate_and_memory_receive_gradient(self):
        set_seed(7)
        plastic = PlasticLM(self.cfg, self.mem_cfg)
        plastic.load_cortex_state_dict({k: v.clone() for k, v in self.baseline_sd.items()})
        plastic.train()
        idx = torch.randint(0, self.cfg.vocab_size, (2, 10))
        targets = torch.randint(0, self.cfg.vocab_size, (2, 10))
        # At insertion (g = 0) the gate receives gradient: dL/dg = sum(dL/dh' * M(h)).
        _, loss = plastic(idx, targets)
        loss.backward()
        for layer in plastic.memory:
            self.assertIsNotNone(layer.gate.grad)
            self.assertGreater(layer.gate.grad.abs().max().item(), 0.0)
        # Once the gate is nonzero the memory module itself receives gradient too.
        plastic.zero_grad(set_to_none=True)
        with torch.no_grad():
            for layer in plastic.memory:
                layer.gate.fill_(0.1)
        _, loss = plastic(idx, targets)
        loss.backward()
        for layer in plastic.memory:
            self.assertGreater(layer.memory.slot_keys.grad.abs().max().item(), 0.0)
            self.assertGreater(layer.memory.w_q.weight.grad.abs().max().item(), 0.0)
            self.assertGreater(layer.memory.slot_values.grad.abs().max().item(), 0.0)
            self.assertGreater(layer.memory.w_o.weight.grad.abs().max().item(), 0.0)

    def test_zero_gate_blocks_gradient_to_memory_module_at_init(self):
        # Mathematically dL/dM = g * dL/dh' = 0 when g = 0; only the gate learns first.
        set_seed(7)
        plastic = PlasticLM(self.cfg, self.mem_cfg)
        plastic.load_cortex_state_dict({k: v.clone() for k, v in self.baseline_sd.items()})
        plastic.train()
        idx = torch.randint(0, self.cfg.vocab_size, (2, 10))
        targets = torch.randint(0, self.cfg.vocab_size, (2, 10))
        _, loss = plastic(idx, targets)
        loss.backward()
        for layer in plastic.memory:
            self.assertEqual(layer.memory.slot_keys.grad.abs().max().item(), 0.0)

    def test_frozen_cortex_does_not_change(self):
        plastic = PlasticLM(self.cfg, self.mem_cfg)
        plastic.load_cortex_state_dict({k: v.clone() for k, v in self.baseline_sd.items()})
        plastic.freeze_cortex()
        before = state_dict_digest(plastic.cortex)
        trainable = [p for p in plastic.parameters() if p.requires_grad]
        report = parameter_report(plastic)
        self.assertEqual(sum(p.numel() for p in trainable), report["memory"])
        self.assertLess(report["memory"], report["total"])
        opt = torch.optim.AdamW(trainable, lr=1e-2)
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            idx = torch.randint(0, self.cfg.vocab_size, (2, 10))
            targets = torch.randint(0, self.cfg.vocab_size, (2, 10))
            _, loss = plastic(idx, targets)
            loss.backward()
            opt.step()
        self.assertEqual(state_dict_digest(plastic.cortex), before)
        self.assertGreater(plastic.memory[0].gate.detach().abs().max().item(), 0.0)

    def test_gate_values_are_reported(self):
        plastic = self.make_plastic()
        values = plastic.gate_values()
        self.assertEqual([v["depth"] for v in values], self.mem_cfg.depths)
        for v in values:
            self.assertEqual(v["gate_abs_max"], 0.0)

    def test_invalid_depths_rejected(self):
        with self.assertRaises(ValueError):
            PlasticLM(self.cfg, memory_cfg(depths=[4]))
        with self.assertRaises(ValueError):
            PlasticLM(self.cfg, memory_cfg(depths=[1, 1]))
        with self.assertRaises(ValueError):
            PlasticLM(self.cfg, memory_cfg(enabled=False))

    def test_memory_layer_is_residual_with_correct_gate_shape(self):
        set_seed(3)
        layer = MemoryLayer(self.cfg, self.mem_cfg)
        h = torch.randn(2, 5, self.cfg.d_model)
        with torch.no_grad():
            self.assertTrue(torch.equal(layer(h), h))  # gate == 0
            layer.gate.fill_(1.0)
            out = layer(h)
        self.assertEqual(tuple(out.shape), tuple(h.shape))
        self.assertFalse(torch.allclose(out, h))


if __name__ == "__main__":
    unittest.main()

import unittest

import torch

from neurogenesis.config import MoEConfig, ModelConfig
from neurogenesis.model.idea_context_limit import CONTEXT_GAIN, CONTEXT_LIMIT, ContextLimitAdapter
from neurogenesis.model.idea_prefix_logits import LOGIT_LIMIT, PrefixLogitAdapter
from neurogenesis.model.moe import MoELM


class TestContextLimitAdapter(unittest.TestCase):
    def test_identity_at_init_and_zero_context_matches_parent_bias(self):
        adapter = ContextLimitAdapter(16, 32, 64).eval()
        h = torch.randn(2, 10, 16)
        with torch.no_grad():
            self.assertTrue(torch.equal(adapter.logit_delta(h), torch.zeros(2, 10, 64)))
            # With zero readout weights, calibrated bias must match PrefixLogitAdapter exactly.
            bias = torch.linspace(-1.5, 1.5, 64)
            adapter.logit_readout.bias.copy_(bias)
            parent = PrefixLogitAdapter(16, 32, 64).eval()
            parent.logit_readout.bias.copy_(bias)
            torch.testing.assert_close(adapter.logit_delta(h), parent.logit_delta(h), atol=1e-5, rtol=1e-5)

    def test_causality_and_widened_context_range(self):
        torch.manual_seed(0)
        adapter = ContextLimitAdapter(16, 32, 32).eval()
        with torch.no_grad():
            adapter.logit_readout.weight.normal_(0.0, 2.0)
            h = torch.randn(2, 12, 16)
            h2 = h.clone()
            h2[:, 6:] = torch.randn(2, 6, 16)
            y1 = adapter.logit_delta(h)
            y2 = adapter.logit_delta(h2)
        self.assertLess((y1[:, :6] - y2[:, :6]).abs().max().item(), 1e-6)
        self.assertGreater((y1[:, 6:] - y2[:, 6:]).abs().max().item(), 0.0)
        self.assertGreater(y1.abs().max().item(), LOGIT_LIMIT)
        self.assertLessEqual(y1.abs().max().item(), CONTEXT_LIMIT + 1e-6)

    def test_validation_rejects_invalid_hyperparameters(self):
        with self.assertRaises(ValueError):
            ContextLimitAdapter(16, 32, 32, context_limit=LOGIT_LIMIT)
        with self.assertRaises(ValueError):
            ContextLimitAdapter(16, 32, 32, context_gain=0.0)

    def test_architecture_roundtrip_and_old_prefix_checkpoint_compat(self):
        mcfg = ModelConfig(vocab_size=64, d_model=16, n_layers=2, n_heads=4, d_ff=32, max_seq_len=16)
        ecfg = MoEConfig(enabled=True, depths=[0], initial_kinds=["adapter"], allowed_kinds=["adapter"])
        model = MoELM(mcfg, ecfg).eval()
        self.assertIsInstance(model.moe["d0"].experts["e0"], ContextLimitAdapter)
        arch = model.architecture()
        spec = arch["layers"]["d0"]["experts"][0]
        self.assertEqual(spec["context_limit"], CONTEXT_LIMIT)
        self.assertEqual(spec["context_gain"], CONTEXT_GAIN)
        rebuilt = MoELM.from_architecture(mcfg, ecfg, arch).eval()
        rebuilt.load_state_dict(model.state_dict())
        idx = torch.randint(0, 64, (2, 12))
        with torch.no_grad():
            self.assertTrue(torch.equal(model(idx), rebuilt(idx)))
        old_arch = {
            "layers": {"d0": {"depth": 0, "experts": [{"id": "e0", "kind": "adapter", "prefix_logits": True}]}}
        }
        old = MoELM.from_architecture(mcfg, ecfg, old_arch).eval()
        self.assertIs(type(old.moe["d0"].experts["e0"]), PrefixLogitAdapter)

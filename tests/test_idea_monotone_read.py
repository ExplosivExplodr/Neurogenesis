import math
import unittest

import torch

from neurogenesis.config import MoEConfig, ModelConfig
from neurogenesis.model.idea_monotone_read import MONO_SLOPES, MonotoneSelfAttention
from neurogenesis.model.moe import MoELM
from neurogenesis.model.transformer import CausalSelfAttention, rope_cache


class TestMonotoneSelfAttention(unittest.TestCase):
    def test_identity_at_init_and_single_token(self):
        cfg = ModelConfig(vocab_size=20, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=16)
        attn = MonotoneSelfAttention(cfg).eval()
        with torch.no_grad():
            attn.proj.weight.zero_()
        cos, sin = rope_cache(16, cfg.head_dim, cfg.rope_theta)
        for t in (1, 8, 16):
            x = torch.randn(2, t, 32)
            with torch.no_grad():
                out = attn(x, cos, sin)
            self.assertEqual(tuple(out.shape), tuple(x.shape))
            self.assertTrue(torch.equal(out, torch.zeros_like(x)))

    def test_causality_no_future_leakage(self):
        torch.manual_seed(0)
        cfg = ModelConfig(vocab_size=20, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=16)
        attn = MonotoneSelfAttention(cfg).eval()
        cos, sin = rope_cache(16, cfg.head_dim, cfg.rope_theta)
        with torch.no_grad():
            x = torch.randn(2, 10, 32)
            x2 = x.clone()
            x2[:, 5:] = torch.randn(2, 5, 32)
            y1, y2 = attn(x, cos, sin), attn(x2, cos, sin)
        self.assertLess((y1[:, :5] - y2[:, :5]).abs().max().item(), 1e-6)
        self.assertGreater((y1[:, 5:] - y2[:, 5:]).abs().max().item(), 0.0)

    def test_length_invariant_primacy_and_content_heads(self):
        self.assertEqual(MONO_SLOPES, (1.0, 0.0, 0.0, -1.0))
        slope = MONO_SLOPES[0]
        for t in (8, 12, 16):
            pos = torch.arange(t, dtype=torch.float32)
            dist = pos[:, None] - pos[None, :]
            causal = torch.ones(t, t, dtype=torch.bool).tril()
            logits = (slope * dist).masked_fill(~causal, float("-inf"))
            weights = logits.softmax(dim=-1)[-1]
            self.assertEqual(int(weights.argmax().item()), 0)
            self.assertAlmostEqual((weights[0] / weights[1]).item(), math.exp(slope), places=5)

    def test_architecture_roundtrip_and_old_checkpoint_compat(self):
        mcfg = ModelConfig(vocab_size=20, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=16)
        ecfg = MoEConfig(enabled=True, depths=[-1], initial_kinds=["transformer_layer"])
        fresh = MoELM(mcfg, ecfg).eval()
        self.assertIsInstance(fresh.moe["d-1"].experts["e0"].attn, MonotoneSelfAttention)
        arch = fresh.architecture()
        self.assertTrue(arch["layers"]["d-1"]["experts"][0]["monotone_read"])
        rebuilt = MoELM.from_architecture(mcfg, ecfg, arch).eval()
        rebuilt.load_state_dict(fresh.state_dict())
        idx = torch.randint(0, 20, (2, 8))
        with torch.no_grad():
            self.assertTrue(torch.equal(fresh(idx), rebuilt(idx)))
        old_arch = {"layers": {"d-1": {"depth": -1, "experts": [{"id": "e0", "kind": "transformer_layer"}]}}}
        old = MoELM.from_architecture(mcfg, ecfg, old_arch).eval()
        self.assertIs(type(old.moe["d-1"].experts["e0"].attn), CausalSelfAttention)

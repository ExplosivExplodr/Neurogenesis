"""Causality, trainability and checkpoint compatibility of the prefix readout."""

import unittest

import torch

from neurogenesis.config import ModelConfig, MoEConfig
from neurogenesis.model.idea_prefix_logits import LOGIT_LIMIT, PrefixLogitAdapter
from neurogenesis.model.moe import MoELM
from neurogenesis.model.structural import ResidualAdapter


class TestPrefixLogits(unittest.TestCase):
    def test_readout_uses_visible_prefix_and_resets_per_sequence(self):
        adapter = PrefixLogitAdapter(d_model=4, hidden=8, vocab_size=6)
        token = torch.tensor([1.0, -1.0, 0.0, 0.0])
        sequence = torch.stack((token, token, -token)).unsqueeze(0).requires_grad_()
        self.assertEqual(adapter.logit_delta(sequence).count_nonzero().item(), 0)
        with torch.no_grad():
            adapter.context_proj.weight.zero_()
            adapter.context_proj.weight[0, 0] = 1.0
            adapter.logit_readout.weight[0, 0] = 0.1
            adapter.logit_readout.bias[1] = 10 * LOGIT_LIMIT

        result = adapter.logit_delta(sequence)
        self.assertLessEqual(result.abs().max().item(), LOGIT_LIMIT)
        for length in (0, 1, 2):
            torch.testing.assert_close(result[:, :length], adapter.logit_delta(sequence[:, :length]))
        # The same last input produces a different correction after prior context.
        self.assertFalse(torch.equal(result[:, -1:], adapter.logit_delta(sequence[:, -1:])))
        result[:, 1, 0].sum().backward()
        self.assertGreater(sequence.grad[:, 0].abs().sum().item(), 0.0)
        self.assertEqual(sequence.grad[:, 2].count_nonzero().item(), 0)

    def test_token_loss_updates_the_initially_zero_readout(self):
        cfg = ModelConfig(vocab_size=12, d_model=8, n_layers=1, n_heads=2, d_ff=16)
        moe = MoEConfig(enabled=True, depths=[0], adapter_hidden=8, router_d_h=8)
        model = MoELM(cfg, moe).requires_grad_(False)
        expert = model.moe["d0"].experts["e0"].requires_grad_(True)
        tokens = torch.tensor([[1, 2, 3]])
        targets = torch.full_like(tokens, 4)
        _, loss = model(tokens, targets)
        loss.backward()
        self.assertTrue(torch.isfinite(expert.logit_readout.bias.grad).all())
        self.assertLess(expert.logit_readout.bias.grad[4].item(), 0.0)
        self.assertIsNone(model.cortex.tok_emb.weight.grad)

    def test_mixed_checkpoint_and_forced_gates_at_both_boundaries(self):
        cfg = ModelConfig(vocab_size=12, d_model=8, n_layers=1, n_heads=2, d_ff=16)
        moe = MoEConfig(enabled=True, depths=[-1, 0], adapter_hidden=8, router_d_h=8)
        legacy = {
            "layers": {
                f"d{depth}": {"depth": depth, "experts": [{"id": "e0", "kind": "adapter"}]}
                for depth in moe.depths
            }
        }
        model = MoELM.from_architecture(cfg, moe, legacy).eval()
        self.assertEqual(model.architecture(), legacy)
        tokens = torch.tensor([[1, 2, 3]])
        mask = torch.tensor([[0.0, 0.5, 1.0]])
        with torch.no_grad():
            for layer in model.moe.values():
                old = layer.experts["e0"]
                old.load_state_dict(ResidualAdapter(cfg.d_model, moe.adapter_hidden).state_dict())
                old.up.bias.fill_(0.02)
            before = model(tokens)
            forced = {lid: model.add_expert(lid, "adapter") for lid in model.moe}
            self.assertTrue(torch.equal(model(tokens), before))

            model.set_forced_gate_mask(mask)
            expected = model(tokens, force_experts=forced)
            for (lid, eid), bias in zip(forced.items(), (0.10, -0.04)):
                expert = model.moe[lid].experts[eid]
                expert.logit_readout.bias[2] = bias
                expected[..., 2] += mask * LOGIT_LIMIT * torch.tanh(torch.tensor(bias / LOGIT_LIMIT))
            torch.testing.assert_close(model(tokens, force_experts=forced), expected)

            arch = model.architecture()
            self.assertTrue(all(layer["experts"][1]["prefix_logits"] for layer in arch["layers"].values()))
            restored = MoELM.from_architecture(cfg, moe, arch).eval()
            restored.load_state_dict(model.state_dict(), strict=True)
            self.assertEqual(restored.architecture(), arch)
            self.assertTrue(torch.equal(restored(tokens), model(tokens)))

    def test_checkpoint_rejects_invalid_prefix_readout_metadata(self):
        cfg = ModelConfig(vocab_size=12, d_model=8, n_layers=1, n_heads=2, d_ff=16)
        moe = MoEConfig(enabled=True, adapter_hidden=8, router_d_h=8)
        for kind, flag in (("transformer_layer", True), ("adapter", 1)):
            entry = {"id": "e0", "kind": kind, "prefix_logits": flag}
            arch = {"layers": {"d-1": {"depth": -1, "experts": [entry]}}}
            with self.assertRaisesRegex(ValueError, "prefix_logits"):
                MoELM.from_architecture(cfg, moe, arch)

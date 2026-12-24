"""Transition reads, expert insertion and mixed-generation checkpoints."""

import math
import unittest

import torch

from neurogenesis.config import ModelConfig, MoEConfig
from neurogenesis.model.idea_successor import READ_SCALE, SuccessorRead
from neurogenesis.model.moe import MoELM
from neurogenesis.model.structural import ExpandableBlock
from neurogenesis.model.transformer import rope_cache


class TestSuccessorRead(unittest.TestCase):
    def test_multiple_matches_and_empty_self_match(self):
        read = SuccessorRead(4)
        with torch.no_grad():
            read.gain.fill_(1.0)
        a, b, c, _ = torch.eye(4)
        x = torch.stack([a, b, a, c, a])[None]
        y = read(x)[0]
        # At the last query the two earlier matches point to b and c.
        # The equally strong self match only contributes to the denominator.
        match = math.exp(2.0)
        expected = (match * (b + c) + 2 * a) / (3 * match + 2)
        torch.testing.assert_close(y[-1], READ_SCALE * expected)
        torch.testing.assert_close(y[1], READ_SCALE * b / (1 + match))
        self.assertTrue(torch.equal(y[:1], read(x[:, :1])[0]))
        self.assertEqual(y[0].count_nonzero().item(), 0)

    def test_prefix_is_causal_in_both_directions_of_autograd(self):
        read = SuccessorRead(4)
        with torch.no_grad():
            read.gain.fill_(0.25)
        x = torch.eye(4)[None].requires_grad_()
        y = read(x)
        torch.testing.assert_close(y[:, :3], read(x[:, :3]))
        y[:, :3].sum().backward()
        self.assertEqual(x.grad[:, 3:].count_nonzero().item(), 0)
        self.assertGreater(x.grad[:, :3].abs().sum().item(), 0)
        zeros = torch.zeros(2, 5, 4)
        self.assertTrue(torch.equal(read(zeros), zeros))

    def test_insertion_is_exact_and_gain_can_learn_immediately(self):
        cfg = ModelConfig(d_model=8, n_heads=2, d_ff=16)
        block = ExpandableBlock(cfg, successor_read=True)
        cos, sin = rope_cache(3, cfg.head_dim, cfg.rope_theta)
        x = torch.eye(8)[[0, 1, 0]][None]
        y = block(x, cos, sin)
        self.assertTrue(torch.equal(y, x))
        y[0, 2, 1].backward()
        grad = block.successor.gain.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad[1].item(), 0)
        self.assertEqual(grad.count_nonzero().item(), 1)

    def test_legacy_and_new_experts_round_trip_together(self):
        cfg = ModelConfig(vocab_size=12, d_model=8, n_layers=1, n_heads=2, d_ff=16)
        moe = MoEConfig(enabled=True, initial_kinds=["transformer_layer"], router_d_h=8)
        entry = {"id": "e0", "kind": "transformer_layer"}
        legacy = {"layers": {"d-1": {"depth": -1, "experts": [entry]}}}
        model = MoELM.from_architecture(cfg, moe, legacy)
        layer = model.moe["d-1"]
        layer.experts["e0"].load_state_dict(ExpandableBlock(cfg).state_dict(), strict=True)
        self.assertEqual(model.architecture(), legacy)
        tokens = torch.tensor([[1, 2, 1, 3]])
        with torch.no_grad():
            before = model(tokens)
            eid = model.add_expert("d-1", "transformer_layer")
            self.assertTrue(torch.equal(before, model(tokens)))
            gates = layer.last_gates.clone()
            layer.experts[eid].successor.gain.fill_(0.1)
            after = model(tokens)
            self.assertFalse(torch.equal(before, after))
            self.assertTrue(torch.equal(gates, layer.last_gates))
            rebuilt = MoELM.from_architecture(cfg, moe, model.architecture())
            rebuilt.load_state_dict(model.state_dict(), strict=True)
            self.assertTrue(torch.equal(rebuilt(tokens), after))

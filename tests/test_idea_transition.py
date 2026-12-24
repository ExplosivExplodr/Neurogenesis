"""Causality, endpoint learning and compatibility with successor-only experts."""

import math
import unittest

import torch

from neurogenesis.config import ModelConfig, MoEConfig
from neurogenesis.model.idea_successor import READ_SCALE, SuccessorRead
from neurogenesis.model.idea_transition import SOURCE_SCALE, TransitionRead
from neurogenesis.model.moe import MoELM
from neurogenesis.model.structural import ExpandableBlock


class TestTransitionRead(unittest.TestCase):
    def test_zero_source_gain_preserves_parent_and_shared_matches(self):
        parent = SuccessorRead(4)
        read = TransitionRead(4)
        a, b, c, _ = torch.eye(4)
        x = torch.stack([a, b, a, c, a])[None]
        with torch.no_grad():
            parent.gain.fill_(0.25)
            read.gain.copy_(parent.gain)
            self.assertTrue(torch.equal(read(x), parent(x)))
            read.source_gain.fill_(1.0)
            extra = (read(x) - parent(x))[0]
        match = math.exp(2.0)
        # The last a matches two past sources. Its own weight reads nothing.
        expected = (2 * match * a + b + c) / (3 * match + 2)
        torch.testing.assert_close(extra[-1], SOURCE_SCALE * expected)
        torch.testing.assert_close(extra[1], SOURCE_SCALE * a / (1 + match))
        self.assertEqual(extra[0].count_nonzero().item(), 0)

    def test_both_gains_learn_from_zero(self):
        read = TransitionRead(4)
        a, b, _, _ = torch.eye(4)
        y = read(torch.stack([a, b])[None])
        self.assertEqual(y.count_nonzero().item(), 0)
        y.sum().backward()
        weight = 1 / (1 + math.exp(2.0))
        torch.testing.assert_close(read.source_gain.grad, SOURCE_SCALE * weight * a)
        torch.testing.assert_close(read.gain.grad, READ_SCALE * weight * b)

    def test_short_inputs_and_prefix_gradients(self):
        read = TransitionRead(4)
        with torch.no_grad():
            read.source_gain.fill_(0.5)
            read.gain.fill_(-0.25)
        x = torch.eye(4)[None].requires_grad_()
        for length in (0, 1):
            short = x[:, :length]
            self.assertTrue(torch.equal(read(short), torch.zeros_like(short)))
        zeros = torch.zeros(2, 4, 4)
        self.assertTrue(torch.equal(read(zeros), zeros))
        prefix = read(x)[:, :3]
        torch.testing.assert_close(prefix, read(x[:, :3]))
        prefix.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad[:, :3].abs().sum().item(), 0)
        self.assertEqual(x.grad[:, 3:].count_nonzero().item(), 0)

    def test_parent_checkpoint_and_new_expert_share_a_layer(self):
        cfg = ModelConfig(vocab_size=12, d_model=8, n_layers=1, n_heads=2, d_ff=16)
        moe = MoEConfig(enabled=True, initial_kinds=["transformer_layer"], router_d_h=8)
        entry = {"id": "e0", "kind": "transformer_layer", "successor_read": True}
        arch = {"layers": {"d-1": {"depth": -1, "experts": [entry]}}}
        model = MoELM.from_architecture(cfg, moe, arch)
        layer = model.moe["d-1"]
        old = ExpandableBlock(cfg, successor_read=True)
        layer.experts["e0"].load_state_dict(old.state_dict(), strict=True)
        self.assertEqual(model.architecture(), arch)
        tokens = torch.tensor([[1, 2, 1, 3]])
        with torch.no_grad():
            layer.experts["e0"].successor.gain.fill_(0.1)
            before = model(tokens)
            eid = model.add_expert("d-1", "transformer_layer")
            self.assertTrue(torch.equal(before, model(tokens)))
            gates = layer.last_gates.clone()
            layer.experts[eid].successor.source_gain.fill_(0.1)
            after = model(tokens)
            self.assertFalse(torch.equal(after, before))
            self.assertTrue(torch.equal(gates, layer.last_gates))
            mixed = model.architecture()
            self.assertTrue(mixed["layers"]["d-1"]["experts"][1]["source_read"])
            restored = MoELM.from_architecture(cfg, moe, mixed)
            restored.load_state_dict(model.state_dict(), strict=True)
            self.assertTrue(torch.equal(restored(tokens), after))

    def test_source_read_requires_a_successor_in_checkpoints(self):
        cfg = ModelConfig(d_model=8, n_layers=1, n_heads=2, d_ff=16)
        moe = MoEConfig(enabled=True, router_d_h=8)
        for flags in ({"source_read": True}, {"successor_read": True, "source_read": 1}):
            entry = {"id": "e0", "kind": "transformer_layer", **flags}
            arch = {"layers": {"d-1": {"depth": -1, "experts": [entry]}}}
            with self.assertRaisesRegex(ValueError, "source_read"):
                MoELM.from_architecture(cfg, moe, arch)

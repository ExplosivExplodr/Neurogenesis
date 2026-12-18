import unittest

import torch

from neurogenesis.config import ModelConfig
from neurogenesis.model import TransformerLM
from neurogenesis.seeding import set_seed


def small_model_cfg(**overrides) -> ModelConfig:
    data = dict(
        vocab_size=128,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=16,
        tie_weights=True,
    )
    data.update(overrides)
    return ModelConfig(**data)


class TestTransformerLM(unittest.TestCase):
    def test_forward_shapes_and_loss(self):
        set_seed(0)
        model = TransformerLM(small_model_cfg())
        idx = torch.randint(0, 128, (2, 8))
        targets = torch.randint(0, 128, (2, 8))
        logits = model(idx)
        self.assertEqual(tuple(logits.shape), (2, 8, 128))
        logits2, loss = model(idx, targets)
        self.assertEqual(tuple(logits2.shape), (2, 8, 128))
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(
            float(loss.detach()),
            float(torch.nn.functional.cross_entropy(logits.detach().reshape(-1, 128), targets.reshape(-1))),
            places=6,
        )

    def test_rejects_sequences_longer_than_context(self):
        model = TransformerLM(small_model_cfg())
        with self.assertRaises(ValueError):
            model(torch.zeros((1, 17), dtype=torch.long))

    def test_weights_are_tied_when_configured(self):
        tied = TransformerLM(small_model_cfg(tie_weights=True))
        self.assertIs(tied.lm_head.weight, tied.tok_emb.weight)
        untied = TransformerLM(small_model_cfg(tie_weights=False))
        self.assertIsNot(untied.lm_head.weight, untied.tok_emb.weight)

    def test_causal_mask(self):
        set_seed(0)
        model = TransformerLM(small_model_cfg()).eval()
        idx = torch.randint(0, 128, (2, 8))
        changed = idx.clone()
        changed[:, 5:] = torch.randint(0, 128, (2, 3))
        with torch.no_grad():
            a = model(idx)
            b = model(changed)
        # positions strictly before the first changed token must be unaffected
        diff = (a[:, :5] - b[:, :5]).abs().max().item()
        self.assertLess(diff, 1e-6)
        # positions after the change should differ
        self.assertGreater((a[:, 5:] - b[:, 5:]).abs().max().item(), 0.0)

    def test_same_seed_same_init_and_step_changes_weights(self):
        set_seed(42)
        m1 = TransformerLM(small_model_cfg())
        set_seed(42)
        m2 = TransformerLM(small_model_cfg())
        for (k1, v1), (k2, v2) in zip(m1.state_dict().items(), m2.state_dict().items()):
            self.assertEqual(k1, k2)
            self.assertTrue(torch.equal(v1, v2))
        opt = torch.optim.AdamW(m1.parameters(), lr=1e-2)
        idx = torch.randint(0, 128, (2, 8))
        targets = torch.randint(0, 128, (2, 8))
        _, loss = m1(idx, targets)
        loss.backward()
        opt.step()
        self.assertFalse(torch.equal(m1.tok_emb.weight, m2.tok_emb.weight))


if __name__ == "__main__":
    unittest.main()

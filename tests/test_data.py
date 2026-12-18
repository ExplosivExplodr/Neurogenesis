import unittest

import numpy as np
import torch

from neurogenesis.config import DataConfig
from neurogenesis.data.lm import evalbatch_starts, sample_lm_batch
from neurogenesis.data.prepare import (
    EOS_TEXT,
    bytes_to_unicode,
    encode_documents,
    split_documents,
    token_byte_lengths,
    train_tokenizer,
)
from neurogenesis.data.synthetic import sample_synthetic_batch, synthetic_spec


class TestSynthetic(unittest.TestCase):
    def setUp(self):
        self.cfg = DataConfig(source="synthetic", synthetic_keys=8, synthetic_pairs=3, synthetic_eval_samples=32)

    def test_spec(self):
        spec = synthetic_spec(self.cfg)
        self.assertEqual(spec["vocab_size"], 18)
        self.assertEqual(spec["seq_len"], 8)
        self.assertEqual(spec["query_marker"], 16)

    def test_batch_shape_and_retrieval_structure(self):
        gen = torch.Generator().manual_seed(0)
        x, answer = sample_synthetic_batch(self.cfg, 64, gen)
        self.assertEqual(tuple(x.shape), (64, 8))
        self.assertEqual(tuple(answer.shape), (64,))
        k, n, marker = 8, 3, 16
        for row in range(64):
            seq = x[row].tolist()
            self.assertEqual(seq[2 * n], marker)
            self.assertTrue(0 <= seq[2 * n + 1] < k)
            keys = seq[0 : 2 * n : 2]
            self.assertEqual(len(set(keys)), n)  # unique keys per example
            for i in range(n):
                self.assertTrue(k <= seq[2 * i + 1] < 2 * k)
            query_key = seq[2 * n + 1]
            partner = seq[2 * keys.index(query_key) + 1]
            self.assertEqual(int(answer[row]), partner)

    def test_batch_is_deterministic_given_seed(self):
        a = sample_synthetic_batch(self.cfg, 8, torch.Generator().manual_seed(123))
        b = sample_synthetic_batch(self.cfg, 8, torch.Generator().manual_seed(123))
        c = sample_synthetic_batch(self.cfg, 8, torch.Generator().manual_seed(124))
        self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))
        self.assertFalse(torch.equal(a[0], c[0]))


class TestTokenisation(unittest.TestCase):
    def test_bytes_to_unicode_is_bijection_over_256_bytes(self):
        table = bytes_to_unicode()
        self.assertEqual(len(table), 256)
        self.assertEqual(len(set(table.values())), 256)

    def test_document_roundtrip_and_byte_accounting(self):
        docs = [
            "Once upon a time there was a little cat.",
            "The cat liked to play in the garden with a red ball.",
            "One day the ball rolled away and the cat was sad.",
            "A kind girl helped the cat find the ball under a tree.",
            "They played together until the sun went down.",
        ] * 4
        tokenizer = train_tokenizer(docs, vocab_size=200)
        eos_id = tokenizer.token_to_id(EOS_TEXT)
        self.assertIsNotNone(eos_id)
        ids = encode_documents(tokenizer, docs, eos_id)
        lengths = token_byte_lengths(tokenizer, tokenizer.get_vocab_size(), eos_id)
        expected_bytes = sum(len(d.encode("utf-8")) for d in docs)
        self.assertEqual(int(lengths[ids].sum()), expected_bytes)
        self.assertEqual(lengths[eos_id], 0)
        self.assertEqual(int((ids == eos_id).sum()), len(docs))
        # decoded documents round-trip exactly
        chunks = np.split(ids, np.where(ids == eos_id)[0] + 1)
        decoded = [tokenizer.decode(chunk[:-1].tolist()).strip() for chunk in chunks if len(chunk) > 1]
        self.assertEqual(decoded, docs)

    def test_split_documents(self):
        text = f"first story{EOS_TEXT}  {EOS_TEXT}second story\n{EOS_TEXT}"
        self.assertEqual(split_documents(text), ["first story", "second story"])

    def test_eval_windows_are_fixed_and_bounded(self):
        self.assertEqual(evalbatch_starts(1000, 16, 4), [0, 16, 32, 48])
        starts = evalbatch_starts(50, 16, 10)
        self.assertTrue(all(s + 17 <= 50 for s in starts))
        self.assertEqual(len(starts), len(set(starts)))

    def test_lm_batch_sampling_is_deterministic_and_resumable(self):
        tokens = np.arange(500, dtype=np.uint16) % 100
        x1, y1 = sample_lm_batch(tokens, 4, 16, seed=1, step=7)
        x2, y2 = sample_lm_batch(tokens, 4, 16, seed=1, step=7)
        x3, y3 = sample_lm_batch(tokens, 4, 16, seed=1, step=8)
        self.assertTrue(torch.equal(x1, x2) and torch.equal(y1, y2))
        self.assertFalse(torch.equal(x1, x3))
        # y is x shifted by one token
        self.assertTrue(torch.equal(y1[:, :-1], x1[:, 1:]))
        self.assertEqual(tuple(x1.shape), (4, 16))
        self.assertTrue(int(x1.min()) >= 0 and int(x1.max()) < 100)


if __name__ == "__main__":
    unittest.main()

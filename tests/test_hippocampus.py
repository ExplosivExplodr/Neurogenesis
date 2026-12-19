import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from neurogenesis.checkpoint import load_into_model, save_checkpoint, state_dict_digest
from neurogenesis.config import HippocampusConfig, ModelConfig, TrainConfig
from neurogenesis.episodic_state import load_episodic_state, save_episodic_state
from neurogenesis.model import HippocampalLM, Hippocampus, TransformerLM
from neurogenesis.seeding import set_seed
from neurogenesis.train import parameter_report


def model_cfg(**overrides) -> ModelConfig:
    data = dict(
        vocab_size=18,
        d_model=32,
        n_layers=3,
        n_heads=4,
        d_ff=64,
        max_seq_len=16,
        tie_weights=True,
    )
    data.update(overrides)
    return ModelConfig(**data)


def hippo_cfg(**overrides) -> HippocampusConfig:
    data = dict(
        enabled=True,
        tap_depths=[0, 2],
        d_h=16,
        n_slots=8,
        n_assoc=8,
        use_episodic=True,
        use_associative=True,
        gate_init=0.0,
    )
    data.update(overrides)
    return HippocampusConfig(**data)


class TestCortexTaps(unittest.TestCase):
    def test_encode_taps_and_forward_are_consistent(self):
        set_seed(0)
        model = TransformerLM(model_cfg()).eval()
        idx = torch.randint(0, 18, (2, 9))
        with torch.no_grad():
            h, taps = model.encode(idx, tap_depths=[0, 2])
            logits_forward = model(idx)
            logits_manual = model.lm_head(model.norm(h))
        self.assertEqual(set(taps), {0, 2})
        self.assertTrue(torch.equal(taps[2], h))  # last block output is the final hidden
        self.assertTrue(torch.equal(logits_forward, logits_manual))
        # no taps requested -> empty dict, same logits
        with torch.no_grad():
            h2, taps2 = model.encode(idx)
        self.assertEqual(taps2, {})
        self.assertTrue(torch.equal(h2, h))

    def test_invalid_tap_depth_rejected(self):
        model = TransformerLM(model_cfg())
        with self.assertRaises(ValueError):
            model.encode(torch.zeros((1, 4), dtype=torch.long), tap_depths=[3])

    def test_memory_layers_and_hippocampus_cannot_be_combined_in_phase2(self):
        from neurogenesis.config import Config, DataConfig, MemoryConfig

        cfg = Config(
            model=model_cfg(),
            memory=MemoryConfig(enabled=True, depths=[1]),
            hippocampus=hippo_cfg(),
            data=DataConfig(source="synthetic", synthetic_keys=8, synthetic_pairs=3),
            train=TrainConfig(steps=4, batch_size=2, seq_len=8, warmup_steps=1),
        )
        with self.assertRaises(ValueError) as ctx:
            cfg.validate()
        self.assertIn("cannot be combined", str(ctx.exception))


class TestHippocampusMechanics(unittest.TestCase):
    def test_relationship_weights_start_uniform_and_sum_to_one(self):
        set_seed(0)
        hippo = Hippocampus(model_cfg(), hippo_cfg()).eval()
        taps = {0: torch.randn(2, 5, 32), 2: torch.randn(2, 5, 32)}
        with torch.no_grad():
            fused, weights = hippo.fuse_taps(taps)
        self.assertEqual(tuple(fused.shape), (2, 5, 16))
        self.assertEqual(tuple(weights.shape), (2, 5, 2))
        self.assertTrue(torch.allclose(weights.sum(dim=-1), torch.ones(2, 5)))
        self.assertTrue(torch.allclose(weights, torch.full_like(weights, 0.5), atol=1e-6))
        # fused equals the mean of the two projected taps at initialisation
        p0 = hippo.tap_proj[0](taps[0])
        p2 = hippo.tap_proj[1](taps[2])
        self.assertTrue(torch.allclose(fused, 0.5 * (p0 + p2), atol=1e-6))
        self.assertIsNotNone(hippo.relationship_summary())
        self.assertEqual(hippo.relationship_summary()["tap_depths"], [0, 2])

    def test_relationship_weights_are_learnable(self):
        set_seed(1)
        hippo = Hippocampus(model_cfg(), hippo_cfg())
        taps = {0: torch.randn(2, 4, 32), 2: torch.randn(2, 4, 32)}
        fused, weights = hippo.fuse_taps(taps)
        fused.sum().backward()
        for score in hippo.tap_score:
            self.assertIsNotNone(score.weight.grad)
            self.assertGreater(score.weight.grad.abs().max().item(), 0.0)
        # at uniform initialisation both taps receive gradient through the projection
        for proj in hippo.tap_proj:
            self.assertGreater(proj.weight.grad.abs().max().item(), 0.0)

    def test_episodic_store_write_read_capacity_and_reset(self):
        @torch.no_grad()
        def run():
            hippo = Hippocampus(model_cfg(), hippo_cfg()).eval()
            empty_read, empty_w = hippo.read_episodic(torch.randn(2, 16))
            self.assertIsNone(empty_read)
            self.assertIsNone(empty_w)
            hippo.reset_episodic(2)
            self.assertEqual(hippo.episodic_count, 0)
            # two streams; stream 0 stores basis vectors as keys, stream 1 different ones
            k0 = torch.eye(16)[:2]  # two slots: e0, e1
            v0 = torch.stack([torch.full((16,), 3.0), torch.full((16,), -2.0)])
            k1 = torch.eye(16)[2:4]  # e2, e3
            v1 = torch.stack([torch.full((16,), 7.0), torch.full((16,), -9.0)])
            keys = torch.stack([k0, k1], dim=0)  # (B=2, S=2, 16)
            vals = torch.stack([v0, v1], dim=0)
            hippo.write_experiences(keys, vals)
            self.assertEqual(hippo.episodic_count, 2)
            q = torch.stack([torch.eye(16)[0], torch.eye(16)[3]], dim=0)  # stream0 asks key0, stream1 asks key3
            read, weights = hippo.read_episodic(q)
            self.assertEqual(tuple(read.shape), (2, 16))
            self.assertEqual(tuple(weights.shape), (2, 2))
            # top slot is the matching one in each stream
            self.assertEqual(int(weights[0].argmax()), 0)
            self.assertEqual(int(weights[1].argmax()), 1)
            self.assertGreater(weights[0, 0].item(), 0.95)
            self.assertGreater(weights[1, 1].item(), 0.95)
            # cosine attention has small cross-talk: the read is dominated by the right value
            self.assertGreater(weights[0, 0].item(), weights[0, 1].item() * 10)
            self.assertTrue(
                (read[0] - v0[0]).norm() < (read[0] - v0[1]).norm()
            )
            self.assertTrue(
                (read[1] - v1[1]).norm() < (read[1] - v1[0]).norm()
            )
            # per-stream query set (B, Q, d_h): each query picks its own stored slot
            qq = torch.stack([torch.eye(16)[:2], torch.eye(16)[2:4]], dim=0)
            read2, weights2 = hippo.read_episodic(qq)
            self.assertEqual(tuple(read2.shape), (2, 2, 16))
            self.assertGreater(weights2[0, 0, 0].item(), 0.95)
            self.assertGreater(weights2[0, 1, 1].item(), 0.95)
            self.assertGreater(weights2[1, 0, 0].item(), 0.95)
            self.assertGreater(weights2[1, 1, 1].item(), 0.95)
            self.assertTrue((read2[0, 0] - v0[0]).norm() < (read2[0, 0] - v0[1]).norm())
            self.assertTrue((read2[1, 1] - v1[1]).norm() < (read2[1, 1] - v1[0]).norm())
            # batch mismatch rejected
            with self.assertRaises(ValueError):
                hippo.read_episodic(torch.randn(3, 16))
            # overflow rejected
            with self.assertRaises(RuntimeError):
                hippo.write_experiences(torch.randn(2, 7, 16), torch.randn(2, 7, 16))
            # reset clears
            hippo.reset_episodic(2)
            self.assertEqual(hippo.episodic_count, 0)
            self.assertIsNone(hippo.read_episodic(torch.randn(2, 16))[0])

        run()

    def test_write_shapes_validated(self):
        hippo = Hippocampus(model_cfg(), hippo_cfg())
        hippo.reset_episodic(2)
        with self.assertRaises(ValueError):
            hippo.write_experiences(torch.randn(2, 3), torch.randn(2, 3))
        with self.assertRaises(ValueError):
            hippo.write_experiences(torch.randn(2, 1, 5), torch.randn(2, 1, 5))

    def test_disabled_memory_paths(self):
        hippo = Hippocampus(model_cfg(), hippo_cfg(use_episodic=False)).eval()
        hippo.reset_episodic(2)
        with self.assertRaises(RuntimeError):
            hippo.write_experiences(torch.randn(2, 1, 16), torch.randn(2, 1, 16))
        read, _ = hippo.read_episodic(torch.randn(2, 16))
        self.assertIsNone(read)

    def test_disabled_associative_path(self):
        hippo = Hippocampus(model_cfg(), hippo_cfg(use_associative=False)).eval()
        self.assertIsNone(hippo.assoc_keys)
        # retrieve still works from episodic memory only
        hippo.reset_episodic(2)
        hippo.write_experiences(torch.randn(2, 1, 16), torch.randn(2, 1, 16))
        read, weights = hippo.retrieve(torch.randn(2, 16))
        self.assertEqual(tuple(read.shape), (2, 16))
        self.assertIsNotNone(weights)


class TestHippocampalLM(unittest.TestCase):
    def setUp(self):
        self.cfg = model_cfg()
        self.hcfg = hippo_cfg()
        set_seed(0)
        self.baseline = TransformerLM(self.cfg).eval()
        self.baseline_sd = {k: v.detach().clone() for k, v in self.baseline.state_dict().items()}

    def _build(self, hcfg=None) -> HippocampalLM:
        set_seed(123)
        model = HippocampalLM(self.cfg, hcfg or self.hcfg).eval()
        model.load_cortex_state_dict({k: v.clone() for k, v in self.baseline_sd.items()})
        return model

    def test_zero_gate_communication_is_exactly_identity(self):
        model = self._build()
        self.assertEqual(model.hippocampus.gate.detach().abs().max().item(), 0.0)
        idx = torch.randint(0, 18, (3, 10))
        with torch.no_grad():
            base = self.baseline(idx)
            lm = model(idx)
        self.assertTrue(torch.equal(base, lm))

        # episodic path: even with experiences written, zero gate leaves logits unchanged
        exp = torch.randint(0, 18, (6, 2))
        with torch.no_grad():
            keys, values = model.encode_experiences(exp)
            model.reset_episodic(3)
            model.write_experiences(keys.reshape(3, 2, -1), values.reshape(3, 2, -1))
            queries = torch.randint(0, 18, (6, 2))
            q_logits = model.query_with_feedback(queries)
            base_q = self.baseline(queries)
        self.assertTrue(torch.equal(q_logits[:, -1, :], base_q[:, -1, :]))

    def test_gradients_at_and_after_zero_gate(self):
        set_seed(7)
        model = HippocampalLM(self.cfg, self.hcfg).train()
        model.load_cortex_state_dict({k: v.clone() for k, v in self.baseline_sd.items()})
        idx = torch.randint(0, 18, (2, 10))
        targets = torch.randint(0, 18, (2, 10))
        _, loss = model(idx, targets)
        loss.backward()
        # at g = 0 only the gate gets gradient (dL/dM = g * dL/dh' = 0)
        self.assertGreater(model.hippocampus.gate.grad.abs().max().item(), 0.0)
        self.assertEqual(model.hippocampus.out_proj.weight.grad.abs().max().item(), 0.0)
        self.assertEqual(model.hippocampus.tap_proj[0].weight.grad.abs().max().item(), 0.0)

        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            model.hippocampus.gate.fill_(0.1)
        _, loss = model(idx, targets)
        loss.backward()
        for name, p in model.hippocampus.named_parameters():
            # key/value encoders and episodic_proj belong to the episodic path, not the LM path
            if "key_net" in name or "value_net" in name or "episodic_proj" in name:
                continue
            if p.grad is None:
                self.fail(f"no gradient for hippocampus.{name}")
            self.assertGreater(p.grad.abs().max().item(), 0.0, name)
        # cortex is also trainable in "full" mode
        self.assertGreater(model.cortex.tok_emb.weight.grad.abs().max().item(), 0.0)

    def test_episodic_retrieval_gradients_reach_encoders(self):
        set_seed(11)
        model = HippocampalLM(self.cfg, self.hcfg).train()
        with torch.no_grad():
            model.hippocampus.gate.fill_(0.2)
        model.reset_episodic(2)
        exp = torch.randint(0, 18, (4, 2))
        keys, values = model.encode_experiences(exp)
        model.write_experiences(keys.reshape(2, 2, -1), values.reshape(2, 2, -1))
        queries = torch.randint(0, 18, (4, 2))
        answers = torch.randint(0, 18, (4,))
        logits, loss = model.query_with_feedback(queries, answers)
        self.assertEqual(tuple(logits.shape), (4, 2, 18))
        loss.backward()
        for net in (model.hippocampus.key_net, model.hippocampus.value_net, model.hippocampus.query_net):
            grad = net[0].weight.grad
            self.assertIsNotNone(grad)
            self.assertGreater(grad.abs().max().item(), 0.0)

    def test_frozen_cortex_stays_intact_while_hippocampus_trains(self):
        model = HippocampalLM(self.cfg, self.hcfg).train()
        model.load_cortex_state_dict({k: v.clone() for k, v in self.baseline_sd.items()})
        model.freeze_cortex()
        before = state_dict_digest(model.cortex)
        trainable = [p for p in model.parameters() if p.requires_grad]
        report = parameter_report(model)
        self.assertEqual(sum(p.numel() for p in trainable), report["hippocampus"])
        self.assertGreater(report["hippocampus"], 0)
        self.assertEqual(report["trainable"], report["hippocampus"])
        opt = torch.optim.AdamW(trainable, lr=1e-2)
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            model.reset_episodic(2)
            exp = torch.randint(0, 18, (4, 2))
            keys, values = model.encode_experiences(exp)
            model.write_experiences(keys.reshape(2, 2, -1), values.reshape(2, 2, -1))
            queries = torch.randint(0, 18, (4, 2))
            answers = torch.randint(0, 18, (4,))
            _, loss = model.query_with_feedback(queries, answers)
            loss.backward()
            opt.step()
        self.assertEqual(state_dict_digest(model.cortex), before)
        self.assertGreater(model.hippocampus.gate.detach().abs().max().item(), 0.0)
        self.assertGreater(model.hippocampus.query_net[0].weight.detach().abs().sum().item(), 0.0)

    def test_load_cortex_rejects_mismatched_anchor(self):
        model = self._build()
        bad = {k: v for k, v in self.baseline_sd.items() if "tok_emb" not in k}
        with self.assertRaises(ValueError):
            model.load_cortex_state_dict(bad)
        wrong_shape = {k: v.clone() for k, v in self.baseline_sd.items()}
        wrong_shape["tok_emb.weight"] = torch.zeros(5, 32)
        with self.assertRaises(ValueError):
            model.load_cortex_state_dict(wrong_shape)

    def test_episodic_state_save_load_roundtrip_and_tamper(self):
        tmp = Path(tempfile.mkdtemp(prefix="ng-epstate-test-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        model = self._build()
        set_seed(4)
        exp = torch.randint(0, 18, (6, 2))
        queries = torch.randint(0, 18, (6, 2))
        with torch.no_grad():
            model.hippocampus.gate.fill_(0.15)
            keys, values = model.encode_experiences(exp)
            model.reset_episodic(3)
            model.write_experiences(keys.reshape(3, 2, -1), values.reshape(3, 2, -1))
            expected = model.query_with_feedback(queries).clone()
            meta = save_episodic_state(tmp / "state", model.hippocampus)
        self.assertEqual(meta["n_streams"], 3)
        self.assertEqual(meta["n_entries"], 2)
        self.assertEqual(meta["d_h"], 16)

        # fresh model instance with identical parameters, empty episodic store
        set_seed(999)
        clone = HippocampalLM(self.cfg, self.hcfg).eval()
        clone.load_state_dict(model.state_dict(), strict=True)
        self.assertIsNone(clone.hippocampus.episodic_state())
        with torch.no_grad():
            unloaded = clone.query_with_feedback(queries)
        self.assertFalse(torch.allclose(unloaded, expected))
        load_episodic_state(tmp / "state", clone.hippocampus)
        with torch.no_grad():
            reloaded = clone.query_with_feedback(queries)
        self.assertTrue(torch.equal(reloaded, expected))
        self.assertEqual(sorted(p.name for p in tmp.iterdir()), ["state"])
        self.assertEqual(sorted(p.name for p in (tmp / "state").iterdir()), ["episodic.safetensors", "meta.json"])

        # tampering is detected
        state_file = tmp / "state" / "episodic.safetensors"
        raw = bytearray(state_file.read_bytes())
        raw[-1] ^= 0xFF
        state_file.write_bytes(bytes(raw))
        with self.assertRaises(ValueError) as ctx:
            load_episodic_state(tmp / "state", clone.hippocampus)
        self.assertIn("checksum", str(ctx.exception))

        # incompatible d_h is rejected
        other = Hippocampus(model_cfg(), hippo_cfg(d_h=32))
        save_bad = tmp / "state2"
        model.hippocampus.load_episodic_state(
            {"keys": torch.zeros(1, 1, 16), "values": torch.zeros(1, 1, 16)}
        )
        save_episodic_state(save_bad, model.hippocampus)
        with self.assertRaises(ValueError) as ctx:
            load_episodic_state(save_bad, other)
        self.assertIn("d_h", str(ctx.exception))

    def test_checkpoint_roundtrip_includes_hippocampus(self):
        tmp = Path(tempfile.mkdtemp(prefix="ng-hippo-ckpt-test-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        model = self._build()
        with torch.no_grad():
            model.hippocampus.gate.fill_(0.2)
        idx = torch.randint(0, 18, (2, 8))
        with torch.no_grad():
            expected = model(idx).clone()
        from neurogenesis.config import Config

        cfg = Config(
            model=self.cfg,
            hippocampus=self.hcfg,
            train=TrainConfig(steps=10, batch_size=2, seq_len=8, warmup_steps=2),
        ).validate()
        path = tmp / "ckpt"
        meta = save_checkpoint(path, model=model, config=cfg, kind="hippocampal", step=3, tokens_seen=24)
        self.assertEqual(meta["kind"], "hippocampal")
        from safetensors.torch import load_file

        saved_keys = load_file(str(path / "model.safetensors")).keys()
        self.assertTrue(any(k.startswith("hippocampus.") for k in saved_keys))
        self.assertTrue(any(k.startswith("cortex.") for k in saved_keys))
        set_seed(55)
        fresh = HippocampalLM(self.cfg, self.hcfg)
        loaded_meta, _ = load_into_model(path, fresh, expected_kind="hippocampal")
        self.assertEqual(loaded_meta["step"], 3)
        fresh.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(fresh(idx), expected))


if __name__ == "__main__":
    unittest.main()

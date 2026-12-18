import json
import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from neurogenesis import CHECKPOINT_FORMAT_VERSION
from neurogenesis.checkpoint import (
    META_FILE,
    TRAIN_STATE_FILE,
    WEIGHTS_FILE,
    load_checkpoint,
    load_into_model,
    read_meta,
    save_checkpoint,
    state_dict_digest,
    verify_checkpoint,
)
from neurogenesis.config import Config, MemoryConfig, ModelConfig, TrainConfig
from neurogenesis.model import PlasticLM, TransformerLM
from neurogenesis.seeding import get_rng_state, set_rng_state, set_seed


def make_cfg(memory: bool = False) -> Config:
    cfg = Config(
        model=ModelConfig(
            vocab_size=64, d_model=32, n_layers=2, n_heads=2, d_ff=64, max_seq_len=16, tie_weights=True
        ),
        memory=MemoryConfig(enabled=memory, depths=[1], n_slots=8, d_mem=16),
        train=TrainConfig(steps=10, batch_size=2, seq_len=8, warmup_steps=2, eval_every=5, save_every=5, log_every=5),
    )
    return cfg.validate()


class TestCheckpoint(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ng-ckpt-test-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))

    def _model_and_cfg(self, memory=False):
        cfg = make_cfg(memory)
        set_seed(0)
        if memory:
            model = PlasticLM(cfg.model, cfg.memory)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        else:
            model = TransformerLM(cfg.model)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: max(0.1, 1.0 - s * 0.01))
        # one optimisation step so the optimizer has state
        opt.zero_grad(set_to_none=True)
        idx = torch.randint(0, 64, (2, 8))
        targets = torch.randint(0, 64, (2, 8))
        _, loss = model(idx, targets)
        loss.backward()
        opt.step()
        sched.step()
        return cfg, model, opt, sched

    def test_save_writes_versioned_directory(self):
        cfg, model, opt, sched = self._model_and_cfg()
        path = self.tmp / "ckpt"
        meta = save_checkpoint(
            path,
            model=model,
            config=cfg,
            kind="baseline",
            step=1,
            tokens_seen=16,
            trainable="all",
            optimizer=opt,
            scheduler=sched,
            data_fingerprint="fp-abc",
        )
        self.assertEqual(meta["format_version"], CHECKPOINT_FORMAT_VERSION)
        self.assertEqual(meta["step"], 1)
        self.assertEqual(meta["tokens_seen"], 16)
        self.assertEqual(meta["data_fingerprint"], "fp-abc")
        for name in (META_FILE, WEIGHTS_FILE, TRAIN_STATE_FILE):
            self.assertTrue((path / name).is_file())
        on_disk = read_meta(path)
        self.assertEqual(on_disk["kind"], "baseline")
        self.assertIn(WEIGHTS_FILE, on_disk["files"])
        self.assertEqual(len(on_disk["files"][WEIGHTS_FILE]["sha256"]), 64)
        # only the checkpoint directory remains in the parent (temp dir cleaned up)
        self.assertEqual([p.name for p in self.tmp.iterdir()], ["ckpt"])

    def test_roundtrip_restores_identical_outputs_cpu(self):
        cfg, model, opt, sched = self._model_and_cfg()
        model.eval()
        idx = torch.randint(0, 64, (2, 8))
        with torch.no_grad():
            expected = model(idx).clone()
        path = self.tmp / "ckpt"
        save_checkpoint(
            path, model=model, config=cfg, kind="baseline", step=5, tokens_seen=80,
            optimizer=opt, scheduler=sched,
        )
        cfg2 = make_cfg()
        set_seed(999)  # different init
        fresh = TransformerLM(cfg2.model)
        with torch.no_grad():
            self.assertFalse(torch.allclose(fresh(idx), expected))
        opt2 = torch.optim.AdamW(fresh.parameters(), lr=1e-3)
        sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lr_lambda=lambda s: max(0.1, 1.0 - s * 0.01))
        meta, _ = load_into_model(path, fresh, optimizer=opt2, scheduler=sched2, expected_kind="baseline")
        self.assertEqual(meta["step"], 5)
        fresh.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(fresh(idx), expected))
        # optimizer / scheduler state restored
        self.assertEqual(sched2.last_epoch, sched.last_epoch)
        self.assertEqual(opt2.param_groups[0]["lr"], opt.param_groups[0]["lr"])
        self.assertTrue(len(opt2.state) > 0)

    def test_plastic_roundtrip(self):
        cfg, model, opt, sched = self._model_and_cfg(memory=True)
        with torch.no_grad():
            model.memory[0].gate.fill_(0.25)
        model.eval()
        idx = torch.randint(0, 64, (2, 8))
        with torch.no_grad():
            expected = model(idx).clone()
        path = self.tmp / "ckpt-plastic"
        save_checkpoint(path, model=model, config=cfg, kind="plastic", step=3, tokens_seen=48, trainable="memory")
        cfg2 = make_cfg(memory=True)
        set_seed(5)
        fresh = PlasticLM(cfg2.model, cfg2.memory)
        load_into_model(path, fresh, expected_kind="plastic")
        fresh.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(fresh(idx), expected))

    def test_rng_state_restored(self):
        cfg, model, opt, sched = self._model_and_cfg()
        path = self.tmp / "ckpt-rng"
        save_checkpoint(path, model=model, config=cfg, kind="baseline", step=1, tokens_seen=16, optimizer=opt, scheduler=sched)
        expected = torch.rand(4)
        set_seed(999)  # perturb RNG
        _ = torch.rand(10)
        load_into_model(path, model, restore_rng=True)
        self.assertTrue(torch.equal(torch.rand(4), expected))

    def test_corrupted_weights_are_rejected(self):
        cfg, model, opt, sched = self._model_and_cfg()
        path = self.tmp / "ckpt-corrupt"
        save_checkpoint(path, model=model, config=cfg, kind="baseline", step=1, tokens_seen=16, optimizer=opt, scheduler=sched)
        weights = path / WEIGHTS_FILE
        data = bytearray(weights.read_bytes())
        data[len(data) // 2] ^= 0xFF
        weights.write_bytes(bytes(data))
        with self.assertRaises(ValueError) as ctx:
            verify_checkpoint(path)
        self.assertIn("checksum", str(ctx.exception))
        with self.assertRaises(ValueError):
            load_checkpoint(path)
        fresh = TransformerLM(cfg.model)
        with self.assertRaises(ValueError):
            load_into_model(path, fresh)

    def test_missing_or_truncated_file_is_rejected(self):
        cfg, model, opt, sched = self._model_and_cfg()
        path = self.tmp / "ckpt-trunc"
        save_checkpoint(path, model=model, config=cfg, kind="baseline", step=1, tokens_seen=16, optimizer=opt, scheduler=sched)
        ts = path / TRAIN_STATE_FILE
        ts.write_bytes(ts.read_bytes()[:-10])
        with self.assertRaises(ValueError):
            verify_checkpoint(path)
        ts.unlink()
        with self.assertRaises(ValueError):
            verify_checkpoint(path)

    def test_unsupported_format_version_is_rejected(self):
        cfg, model, opt, sched = self._model_and_cfg()
        path = self.tmp / "ckpt-version"
        save_checkpoint(path, model=model, config=cfg, kind="baseline", step=1, tokens_seen=16, optimizer=opt, scheduler=sched)
        meta = json.loads((path / META_FILE).read_text())
        meta["format_version"] = CHECKPOINT_FORMAT_VERSION + 99
        (path / META_FILE).write_text(json.dumps(meta))
        with self.assertRaises(ValueError) as ctx:
            verify_checkpoint(path)
        self.assertIn("format_version", str(ctx.exception))

    def test_shape_mismatch_is_rejected_on_load(self):
        cfg, model, opt, sched = self._model_and_cfg()
        path = self.tmp / "ckpt-shape"
        save_checkpoint(path, model=model, config=cfg, kind="baseline", step=1, tokens_seen=16, optimizer=opt, scheduler=sched)
        other_cfg = Config(
            model=ModelConfig(vocab_size=64, d_model=64, n_layers=2, n_heads=2, d_ff=64, max_seq_len=16),
            memory=MemoryConfig(enabled=False),
            train=TrainConfig(steps=10, batch_size=2, seq_len=8, warmup_steps=2, eval_every=5, save_every=5, log_every=5),
        ).validate()
        set_seed(0)
        with self.assertRaises(ValueError):
            load_into_model(path, TransformerLM(other_cfg.model))

    def test_overwrite_is_atomic_and_leaves_no_temp_dirs(self):
        cfg, model, opt, sched = self._model_and_cfg()
        path = self.tmp / "ckpt-swap"
        save_checkpoint(path, model=model, config=cfg, kind="baseline", step=1, tokens_seen=16, optimizer=opt, scheduler=sched)
        first_digest = state_dict_digest(model)
        # mutate then save again to the same path
        with torch.no_grad():
            model.tok_emb.weight.add_(0.01)
        save_checkpoint(path, model=model, config=cfg, kind="baseline", step=2, tokens_seen=32, optimizer=opt, scheduler=sched)
        loaded = load_checkpoint(path)
        self.assertEqual(loaded["meta"]["step"], 2)
        self.assertNotEqual(state_dict_digest(model), first_digest)
        self.assertEqual([p.name for p in self.tmp.iterdir()], ["ckpt-swap"])
        self.assertFalse(any(name.startswith(".") for name in [p.name for p in self.tmp.iterdir()]))
        # the loaded weights equal the mutated weights
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(loaded["state_dict"][key], value))


if __name__ == "__main__":
    unittest.main()

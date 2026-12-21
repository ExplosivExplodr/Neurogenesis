import json
import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from neurogenesis.checkpoint import load_checkpoint, state_dict_digest
from neurogenesis.config import (
    Config,
    StructuralConfig,
    apply_overrides,
    load_config,
)
from neurogenesis.data.synthetic import synthetic_train_batch
from neurogenesis.model import (
    ExpandableLM,
    ExpandableBlock,
    ResidualAdapter,
    TransformerLM,
    count_module_params,
    make_structural_module,
)
from neurogenesis.proposer import HippocampalProposer, Proposal
from neurogenesis.seeding import set_seed
from neurogenesis.structural import (
    ArchitectureManager,
    evaluate_model,
    load_expanded_checkpoint,
    proposal_feasibility,
    relative_improvement,
    save_expanded_checkpoint,
    train_candidate_module,
)

ROOT = Path(__file__).resolve().parent.parent
QUIET = lambda *a, **k: None  # noqa: E731


def model_cfg() -> Config:
    from neurogenesis.config import ModelConfig

    return ModelConfig(
        vocab_size=18, d_model=32, n_layers=3, n_heads=4, d_ff=64, max_seq_len=16, tie_weights=True
    )


def struct_cfg(**overrides) -> StructuralConfig:
    data = dict(
        enabled=True,
        allowed_types=["transformer_layer", "adapter", "memory_layer"],
        candidate_depths=[-1, 0, 1, 2],
        adapter_hidden=32,
        memory_n_slots=8,
        memory_d_mem=16,
        max_new_params=50000,
        max_extra_modules=2,
        max_layer_increase=1,
        train_steps=4,
        batch_size=8,
        seq_len=8,
        lr=0.01,
        warmup_steps=1,
        min_lr_ratio=0.5,
        weight_decay=0.0,
        grad_clip=1.0,
        min_relative_improvement=1e-3,
        eval_windows=4,
        seed=0,
        max_rounds=2,
        probe_batch_size=4,
        probe_seq_len=8,
    )
    data.update(overrides)
    return StructuralConfig(**data)


def synth_config(**structural_overrides) -> Config:
    return Config.from_dict(
        {
            "model": {
                "vocab_size": 18,
                "d_model": 32,
                "n_layers": 3,
                "n_heads": 4,
                "d_ff": 64,
                "max_seq_len": 16,
                "tie_weights": True,
            },
            "structural": {
                "enabled": True,
                "allowed_types": ["transformer_layer", "adapter", "memory_layer"],
                "candidate_depths": [-1, 0, 2],
                "adapter_hidden": 32,
                "memory_n_slots": 8,
                "memory_d_mem": 16,
                "max_new_params": 50000,
                "max_extra_modules": 2,
                "max_layer_increase": 1,
                "train_steps": 6,
                "batch_size": 8,
                "seq_len": 8,
                "lr": 0.003,
                "warmup_steps": 2,
                "min_lr_ratio": 0.1,
                "weight_decay": 0.0,
                "grad_clip": 1.0,
                "min_relative_improvement": 0.001,
                "eval_windows": 4,
                "seed": 0,
                "max_rounds": 1,
                "probe_batch_size": 4,
                "probe_seq_len": 8,
                **structural_overrides,
            },
            "data": {
                "source": "synthetic",
                "synthetic_keys": 8,
                "synthetic_pairs": 3,
                "synthetic_eval_samples": 32,
            },
            "train": {
                "mode": "full",
                "steps": 1,
                "batch_size": 8,
                "seq_len": 8,
                "warmup_steps": 0,
                "eval_every": 1,
                "log_every": 1,
                "save_every": 1,
                "device": "cpu",
            },
        }
    ).validate()


class TestExpandableModel(unittest.TestCase):
    def setUp(self):
        set_seed(0)
        self.mcfg = model_cfg()
        self.scfg = struct_cfg()
        self.anchor = TransformerLM(self.mcfg).eval()
        self.anchor_sd = {k: v.detach().clone() for k, v in self.anchor.state_dict().items()}
        self.model = ExpandableLM(self.mcfg, self.scfg).eval()
        self.model.load_cortex_state_dict({k: v.clone() for k, v in self.anchor_sd.items()})

    def test_cortex_matches_anchor_and_state_dict_keys(self):
        idx = torch.randint(0, 18, (2, 9))
        with torch.no_grad():
            self.assertTrue(torch.equal(self.model(idx), self.anchor(idx)))
        self.assertEqual(set(self.model.cortex.state_dict()), set(self.anchor_sd))

    def test_all_module_types_are_exactly_identity_at_insertion(self):
        idx = torch.randint(0, 18, (2, 9))
        with torch.no_grad():
            before = self.model(idx)
        for kind in ("transformer_layer", "adapter", "memory_layer"):
            for depth in (-1, 0, 1, 2):
                module = make_structural_module(kind, self.mcfg, self.scfg)
                mid = self.model.next_module_id()
                self.model.insert_module(mid, kind, module, depth)
                with torch.no_grad():
                    after = self.model(idx)
                self.assertTrue(torch.equal(before, after), f"{kind} at {depth}")
                self.assertTrue(all(k.startswith("cortex.") or k.startswith("extra.") for k in self.model.state_dict()))
                self.model.remove_module(mid)
        self.assertEqual(self.model.architecture(), {"stack": ["base:0", "base:1", "base:2"], "extras": {}})

    def test_zero_init_module_structure(self):
        block = make_structural_module("transformer_layer", self.mcfg, self.scfg)
        self.assertIsInstance(block, ExpandableBlock)
        self.assertEqual(block.attn.proj.weight.detach().abs().max().item(), 0.0)
        self.assertEqual(block.mlp.w_down.weight.detach().abs().max().item(), 0.0)
        adapter = make_structural_module("adapter", self.mcfg, self.scfg)
        self.assertIsInstance(adapter, ResidualAdapter)
        self.assertEqual(adapter.up.weight.detach().abs().max().item(), 0.0)
        memory = make_structural_module("memory_layer", self.mcfg, self.scfg)
        self.assertEqual(memory.gate.detach().abs().max().item(), 0.0)
        with self.assertRaises(ValueError):
            make_structural_module("unknown", self.mcfg, self.scfg)

    def test_insertion_order_and_stack(self):
        a = make_structural_module("adapter", self.mcfg, self.scfg)
        b = make_structural_module("adapter", self.mcfg, self.scfg)
        self.model.insert_module("m0", "adapter", a, 1)
        self.model.insert_module("m1", "adapter", b, -1)
        self.assertEqual(
            self.model.stack, ["extra:m1", "base:0", "base:1", "extra:m0", "base:2"]
        )
        # inserting at the same base depth goes directly after the base layer
        c = make_structural_module("adapter", self.mcfg, self.scfg)
        self.model.insert_module("m2", "adapter", c, 1)
        self.assertEqual(
            self.model.stack, ["extra:m1", "base:0", "base:1", "extra:m2", "extra:m0", "base:2"]
        )
        with self.assertRaises(ValueError):
            self.model.insert_module("m0", "adapter", a, 0)
        with self.assertRaises(ValueError):
            self.model.insert_module("m9", "adapter", a, 5)
        with self.assertRaises(KeyError):
            self.model.remove_module("nope")

    def test_trained_module_changes_logits_and_only_its_params_are_trainable(self):
        idx = torch.randint(0, 18, (2, 9))
        targets = torch.randint(0, 18, (2, 9))
        module = make_structural_module("adapter", self.mcfg, self.scfg)
        self.model.insert_module("m0", "adapter", module, 1)
        for p in self.model.parameters():
            p.requires_grad_(False)
        for p in module.parameters():
            p.requires_grad_(True)
        with torch.no_grad():
            before = self.model(idx)[:, -1].clone()
        opt = torch.optim.AdamW(module.parameters(), lr=1e-2)
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            _, loss = self.model(idx, targets)
            loss.backward()
            opt.step()
        with torch.no_grad():
            after = self.model(idx)[:, -1].clone()
        self.assertFalse(torch.allclose(before, after))
        # up-projection moved; cortex unchanged
        self.assertGreater(module.up.weight.detach().abs().max().item(), 0.0)
        self.assertEqual(state_dict_digest(self.model.cortex), state_dict_digest(self.anchor))

    def test_load_cortex_rejects_mismatch(self):
        bad = {k: v for k, v in self.anchor_sd.items() if "tok_emb" not in k}
        with self.assertRaises(ValueError):
            self.model.load_cortex_state_dict(bad)
        wrong = {k: v.clone() for k, v in self.anchor_sd.items()}
        wrong["tok_emb.weight"] = torch.zeros(4, 32)
        with self.assertRaises(ValueError):
            self.model.load_cortex_state_dict(wrong)

    def test_architecture_roundtrip(self):
        module = make_structural_module("adapter", self.mcfg, self.scfg)
        self.model.insert_module("m0", "adapter", module, 1)
        with torch.no_grad():
            module.up.weight.normal_()
            module.up.bias.normal_()
        idx = torch.randint(0, 18, (2, 9))
        with torch.no_grad():
            expected = self.model(idx).clone()
        arch = self.model.architecture()
        restored = ExpandableLM.from_architecture(self.mcfg, self.scfg, arch)
        restored.load_state_dict(self.model.state_dict(), strict=True)
        restored.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(restored(idx), expected))
        self.assertEqual(restored.architecture(), arch)
        self.assertEqual(restored.next_module_id(), "m1")

    def test_invalid_architecture_rejected(self):
        with self.assertRaises(ValueError):
            ExpandableLM.from_architecture(self.mcfg, self.scfg, {"stack": ["base:0"], "extras": {}})
        with self.assertRaises(ValueError):
            ExpandableLM.from_architecture(
                self.mcfg,
                self.scfg,
                {"stack": ["base:0", "base:1", "base:2", "extra:m0"], "extras": {}},
            )
        with self.assertRaises(ValueError):
            ExpandableLM.from_architecture(
                self.mcfg,
                self.scfg,
                {
                    "stack": ["base:0", "base:1", "base:2", "extra:m0"],
                    "extras": {"m0": {"kind": "bogus"}},
                },
            )
        with self.assertRaises(ValueError):
            ExpandableLM.from_architecture(
                self.mcfg,
                self.scfg,
                {"stack": ["base:0", "base:1", "base:2"], "extras": {"m0": {"kind": "adapter"}}},
            )

    def test_extra_stats(self):
        stats = self.model.extra_stats()
        self.assertEqual(stats["extra_params"], 0)
        self.assertEqual(stats["transformer_layers_added"], 0)
        for kind in ("transformer_layer", "adapter"):
            self.model.insert_module(
                self.model.next_module_id(), kind, make_structural_module(kind, self.mcfg, self.scfg), 1
            )
        stats = self.model.extra_stats()
        self.assertEqual(len(stats["modules"]), 2)
        self.assertEqual(stats["transformer_layers_added"], 1)
        self.assertGreater(stats["extra_params"], 0)
        self.assertEqual(stats["extra_params"], sum(count_module_params(m) for m in self.model.extra.values()))


class TestProposer(unittest.TestCase):
    def test_profile_demand_and_ranking(self):
        set_seed(0)
        mcfg = model_cfg()
        scfg = struct_cfg()
        model = ExpandableLM(mcfg, scfg).eval()
        proposer = HippocampalProposer(mcfg, scfg)
        x = torch.randint(0, 18, (4, 8))
        profile = proposer.profile(model, x)
        self.assertEqual(set(profile["demand"]), {"-1", "0", "1", "2"})
        self.assertEqual(set(profile["relationship_weights"]), {"0", "1", "2"})
        self.assertAlmostEqual(sum(profile["demand"].values()), 1.0, places=5)
        self.assertTrue(all(v > 0 for v in profile["demand"].values()))
        proposals = proposer.propose(model, x)
        self.assertEqual(len(proposals), 3 * 4)
        scores = [p.score for p in proposals]
        self.assertEqual(scores, sorted(scores, reverse=True))
        # transformer layer has the highest prior, so for the top depth it should be first
        top_slot = max(profile["demand"], key=lambda k: profile["demand"][k])
        top = proposals[0]
        self.assertEqual(top.module_type, "transformer_layer")
        self.assertEqual(top.after_base_depth, int(top_slot))
        self.assertAlmostEqual(sum(p.score for p in proposals), sum(proposer.type_prior.values()), places=4)

    def test_rejected_excluded_and_outcome_updates(self):
        set_seed(0)
        mcfg = model_cfg()
        scfg = struct_cfg()
        model = ExpandableLM(mcfg, scfg).eval()
        proposer = HippocampalProposer(mcfg, scfg)
        x = torch.randint(0, 18, (4, 8))
        proposals = proposer.propose(model, x)
        rejected = {(proposals[0].module_type, proposals[0].after_base_depth)}
        nxt = proposer.propose(model, x, rejected=rejected)
        self.assertNotIn((proposals[0].module_type, proposals[0].after_base_depth), [(p.module_type, p.after_base_depth) for p in nxt])
        # accept a big gain for memory_layer -> its factor rises
        before_factor = proposer.type_factor("memory_layer")
        mp = next(p for p in proposals if p.module_type == "memory_layer")
        proposer.record_outcome(mp, 0.5, True)
        proposer.record_outcome(mp, -0.1, False)
        self.assertGreater(proposer.type_factor("memory_layer"), before_factor)
        stats = proposer.stats()
        self.assertEqual(stats["relationships_seen"], 2)
        self.assertIn("memory_layer", stats["type_gains"])
        self.assertEqual(proposer.depth_factor(mp.after_base_depth), 1.0 + 0.5)

    def test_rejects_invalid_config(self):
        with self.assertRaises(ValueError):
            HippocampalProposer(model_cfg(), struct_cfg(enabled=False))


class TestFeasibility(unittest.TestCase):
    def test_budgets_and_caps(self):
        mcfg = model_cfg()
        scfg = struct_cfg(max_extra_modules=2, max_layer_increase=1, max_new_params=1000)
        model = ExpandableLM(mcfg, scfg).eval()
        cfg = synth_config(max_new_params=20000, max_extra_modules=2, max_layer_increase=1)
        p = Proposal("adaptor", 0, 1.0, 1.0, {})
        self.assertIn("not in allowed_types", proposal_feasibility(model, cfg, p))
        p = Proposal("adapter", 99, 1.0, 1.0, {})
        self.assertIn("candidate depths", proposal_feasibility(model, cfg, p))
        # huge module rejected by max_new_params
        small_cfg = synth_config(max_new_params=10)
        p = Proposal("adapter", 0, 1.0, 1.0, {})
        self.assertIn("max_new_params", proposal_feasibility(model, small_cfg, p))
        # feasible adapter
        self.assertIsNone(proposal_feasibility(model, cfg, p))
        # add a transformer layer; a second one breaks max_layer_increase=1
        model.insert_module("m0", "transformer_layer", make_structural_module("transformer_layer", mcfg, scfg), 0)
        self.assertIsNone(proposal_feasibility(model, cfg, Proposal("adapter", 0, 1.0, 1.0, {})))
        self.assertIn("max_layer_increase", proposal_feasibility(model, cfg, Proposal("transformer_layer", 0, 1.0, 1.0, {})))
        model.insert_module("m1", "adapter", make_structural_module("adapter", mcfg, scfg), 0)
        self.assertIn("max_extra_modules", proposal_feasibility(model, cfg, Proposal("adapter", 0, 1.0, 1.0, {})))
        # disabled structural config rejects everything
        self.assertIn("structural.enabled", proposal_feasibility(model, synth_config(enabled=False), p))


class TestExpandedCheckpoints(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ng-struct-ckpt-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))

    def test_save_load_expanded_roundtrip(self):
        cfg = synth_config()
        set_seed(0)
        model = ExpandableLM(cfg.model, cfg.structural).eval()
        mod = make_structural_module("transformer_layer", cfg.model, cfg.structural)
        model.insert_module("m0", "transformer_layer", mod, 1)
        with torch.no_grad():
            mod.attn.proj.weight.normal_(0, 0.02)
            mod.mlp.w_down.weight.normal_(0, 0.02)
        idx = torch.randint(0, 18, (2, 8))
        with torch.no_grad():
            expected = model(idx).clone()
        path = self.tmp / "expanded"
        meta = save_expanded_checkpoint(path, model, cfg, step=1, metrics={"score": 1.0})
        self.assertEqual(meta["kind"], "expanded")
        self.assertEqual(meta["trainable"], "new_modules")
        loaded, lmeta = load_expanded_checkpoint(path, cfg)
        self.assertEqual(lmeta["step"], 1)
        self.assertEqual(loaded.architecture(), model.architecture())
        loaded.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(loaded(idx), expected))
        self.assertTrue(any(k.startswith("extra.m0.") for k in load_checkpoint(path)["state_dict"]))

    def test_load_rejects_wrong_config_and_non_expanded_kind(self):
        cfg = synth_config()
        model = ExpandableLM(cfg.model, cfg.structural).eval()
        path = self.tmp / "expanded"
        save_expanded_checkpoint(path, model, cfg, step=1)
        other = synth_config(adapter_hidden=64)
        with self.assertRaises(ValueError):
            load_expanded_checkpoint(path, other)
        # tampering is caught by the standard checkpoint validation
        weights = path / "model.safetensors"
        raw = bytearray(weights.read_bytes())
        raw[-1] ^= 0xFF
        weights.write_bytes(bytes(raw))
        with self.assertRaises(ValueError):
            load_expanded_checkpoint(path)


class TestArchitectureManager(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ng-struct-mgr-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.cfg = synth_config()
        set_seed(0)
        self.model = ExpandableLM(self.cfg.model, self.cfg.structural).eval()
        self.model.load_cortex_state_dict({k: v.clone() for k, v in TransformerLM(self.cfg.model).state_dict().items()})

    def _manager(self, cfg=None, evaluate_fn=None, train_fn=None):
        mgr = ArchitectureManager(
            self.model,
            cfg or self.cfg,
            device="cpu",
            log=QUIET,
            evaluate_fn=evaluate_fn,
            train_fn=train_fn or (lambda m, ids, seed_offset: {"steps": cfg.structural.train_steps if cfg else self.cfg.structural.train_steps, "loss_first": 1.0, "loss_last": 0.5}),
        )
        mgr.set_checkpoint_dir(self.tmp / "ckpts")
        return mgr

    def test_real_evaluate_model_and_relative_improvement(self):
        ev = evaluate_model(self.model, self.cfg, None, torch.device("cpu"))
        self.assertEqual(ev["direction"], "higher")
        self.assertTrue(0.0 <= ev["score"] <= 1.0)
        self.assertAlmostEqual(relative_improvement(1.0, 1.1, "higher"), 0.1)
        self.assertAlmostEqual(relative_improvement(1.0, 0.9, "lower"), 0.1)
        with self.assertRaises(ValueError):
            relative_improvement(1.0, 1.0, "sideways")

    def test_accept_then_save_checkpoint(self):
        cfg = synth_config(min_relative_improvement=0.5, max_rounds=1, max_extra_modules=1, train_steps=2, warmup_steps=0)
        mgr = self._manager(
            cfg,
            evaluate_fn=lambda m: {"score": 1.0 + len(m.extra), "direction": "higher", "raw": {"n": len(m.extra)}},
        )
        recs = mgr.run(max_rounds=1, max_attempts=1)
        self.assertEqual(len(recs), 1)
        r = recs[0]
        self.assertTrue(r.accepted)
        self.assertFalse(r.rolled_back)
        self.assertTrue(r.identity_preserved)
        self.assertTrue(r.cortex_intact)
        self.assertIsNotNone(r.checkpoint)
        self.assertEqual(len(self.model.extra), 1)
        self.assertEqual(len(self.model.architecture()["extras"]), 1)
        loaded, meta = load_expanded_checkpoint(r.checkpoint, cfg)
        self.assertEqual(loaded.architecture(), self.model.architecture())
        self.assertEqual(meta["kind"], "expanded")

    def test_reject_rolls_back_bitwise(self):
        cfg = synth_config(min_relative_improvement=0.01, max_rounds=1)
        mgr = self._manager(
            cfg, evaluate_fn=lambda m: {"score": 1.0, "direction": "higher", "raw": {}}
        )
        before_digest = state_dict_digest(self.model)
        before_arch = self.model.architecture()
        recs = mgr.run(max_rounds=1, max_attempts=1)
        r = recs[0]
        self.assertFalse(r.accepted)
        self.assertTrue(r.rolled_back)
        self.assertTrue(r.rolled_back_digest_equal)
        self.assertIsNone(r.checkpoint)
        self.assertEqual(state_dict_digest(self.model), before_digest)
        self.assertEqual(self.model.architecture(), before_arch)
        self.assertEqual(len(self.model.extra), 0)

    def test_run_respects_attempt_and_round_budgets_and_infeasible_proposals(self):
        cfg = synth_config(min_relative_improvement=0.5, max_rounds=2, max_extra_modules=2, max_layer_increase=0, train_steps=1, warmup_steps=0)
        mgr = self._manager(
            cfg, evaluate_fn=lambda m: {"score": 1.0 + len(m.extra), "direction": "higher", "raw": {}}
        )
        recs = mgr.run()
        # max_layer_increase=0 makes transformer layers infeasible; adapters/memory are feasible.
        self.assertEqual(len(recs), 2)
        self.assertTrue(all(r.accepted for r in recs))
        self.assertTrue(all(r.proposal["module_type"] != "transformer_layer" for r in recs))
        self.assertEqual(len(self.model.extra), 2)
        # no more feasible growth: a further run accepts nothing
        before = len(self.model.extra)
        more = mgr.run()
        self.assertEqual(len(self.model.extra), before)
        self.assertEqual(len(more), 2)

    def test_infeasible_direct_validation_is_rejected_without_training(self):
        mgr = self._manager(
            self.cfg, evaluate_fn=lambda m: {"score": 1.0, "direction": "higher", "raw": {}}
        )
        rec = mgr.validate_proposal(Proposal("adapter", 99, 1.0, 1.0, {}))
        self.assertFalse(rec.accepted)
        self.assertFalse(rec.rolled_back)
        self.assertIn("infeasible", rec.reason)
        self.assertEqual(len(self.model.extra), 0)

    def test_disabled_structural_manager_rejected(self):
        cfg = synth_config(enabled=False)
        with self.assertRaises(ValueError):
            ArchitectureManager(self.model, cfg, log=QUIET, evaluate_fn=lambda m: {"score": 1.0, "direction": "higher", "raw": {}})
        with self.assertRaises(TypeError):
            ArchitectureManager(TransformerLM(self.cfg.model), self.cfg, log=QUIET, evaluate_fn=lambda m: {"score": 1.0, "direction": "higher", "raw": {}})

    def test_integration_real_synthetic_task(self):
        cfg = synth_config(max_rounds=1, train_steps=3, warmup_steps=1)
        mgr = self._manager(cfg)
        recs = mgr.run(max_rounds=1, max_attempts=1)
        self.assertEqual(len(recs), 1)
        r = recs[0]
        self.assertTrue(r.identity_preserved)
        self.assertTrue(r.cortex_intact)
        # With 3 steps from a random cortex improvement is not expected; either way state must be consistent.
        if r.accepted:
            self.assertEqual(len(self.model.extra), 1)
            self.assertIsNotNone(r.checkpoint)
        else:
            self.assertTrue(r.rolled_back and r.rolled_back_digest_equal)
            self.assertEqual(len(self.model.extra), 0)
        summary = mgr.summary()
        self.assertEqual(summary["attempts"], 1)
        self.assertEqual(summary["extra"]["extra_params"], sum(m["params"] for m in summary["extra"]["modules"].values()))
        json.dumps(summary)

    def test_restore_from_checkpoint_rolls_back_architecture(self):
        cfg = synth_config(min_relative_improvement=0.5, max_rounds=1, max_extra_modules=1, max_layer_increase=0, train_steps=1, warmup_steps=0)
        mgr = self._manager(
            cfg, evaluate_fn=lambda m: {"score": 1.0 + len(m.extra), "direction": "higher", "raw": {}}
        )
        recs = mgr.run(max_rounds=1, max_attempts=1)
        ckpt = recs[0].checkpoint
        self.assertEqual(len(mgr.model.extra), 1)
        restored = mgr.restore(ckpt)
        self.assertEqual(restored.architecture(), mgr.model.architecture())
        self.assertEqual(len(restored.extra), 1)

    def test_train_candidate_only_trains_new_module(self):
        cfg = synth_config(train_steps=3, warmup_steps=1, batch_size=8, seq_len=8)
        module = make_structural_module("adapter", cfg.model, cfg.structural)
        self.model.insert_module("m0", "adapter", module, 0)
        cortex_before = state_dict_digest(self.model.cortex)
        seed_before = self.model.state_dict()["extra.m0.down.weight"].clone()
        info = train_candidate_module(self.model, ["m0"], cfg, data=None, device="cpu", seed_offset=0)
        self.assertEqual(info["steps"], 3)
        self.assertGreater(info["trainable_params"], 0)
        self.assertEqual(state_dict_digest(self.model.cortex), cortex_before)
        # new module's up-projection has moved (identity gate opened), its down weight moved too after first step
        self.assertGreater(self.model.extra["m0"].up.weight.detach().abs().max().item(), 0.0)
        self.assertFalse(torch.equal(self.model.extra["m0"].down.weight, seed_before))


class TestStructuralConfig(unittest.TestCase):
    def test_shipped_configs_load(self):
        for name in ("structure_tiny.yaml", "structure_synthetic.yaml"):
            cfg = load_config(ROOT / "configs" / name)
            self.assertTrue(cfg.structural.enabled)

    def test_config_validation(self):
        base = load_config(ROOT / "configs" / "structure_synthetic.yaml")
        with self.assertRaises(ValueError):
            apply_overrides(base, ["structural.candidate_depths=[-2]"])
        with self.assertRaises(ValueError):
            apply_overrides(base, ["structural.candidate_depths=[2]"])
        with self.assertRaises(ValueError):
            apply_overrides(base, ["structural.candidate_depths=[0, 0]"])
        with self.assertRaises(ValueError):
            apply_overrides(base, ["structural.allowed_types=[bogus]"])
        with self.assertRaises(ValueError):
            apply_overrides(base, ["structural.allowed_types=[]"])
        with self.assertRaises(ValueError):
            apply_overrides(base, ["structural.type_prior={bogus: 1.0}"])
        with self.assertRaises(ValueError):
            apply_overrides(base, ["structural.min_relative_improvement=-0.1"])
        with self.assertRaises(ValueError):
            apply_overrides(base, ["structural.warmup_steps=99999"])
        with self.assertRaises(ValueError):
            apply_overrides(base, ["structural.seq_len=999"])
        # combining with other plastic systems is rejected
        with self.assertRaises(ValueError):
            apply_overrides(base, ["memory.enabled=true", "memory.depths=[0]"])
        with self.assertRaises(ValueError):
            apply_overrides(base, ["fast_weights.enabled=true"])
        with self.assertRaises(ValueError):
            apply_overrides(base, ["hippocampus.enabled=true"])
        # valid customisation
        cfg = apply_overrides(base, ["structural.candidate_depths=[0]", "structural.max_rounds=3"])
        self.assertEqual(cfg.structural.candidate_depths, [0])
        self.assertEqual(cfg.structural.max_rounds, 3)


if __name__ == "__main__":
    unittest.main()

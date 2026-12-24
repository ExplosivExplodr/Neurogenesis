import json
import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from neurogenesis.checkpoint import load_checkpoint, state_dict_digest
from neurogenesis.config import Config, MoEConfig, apply_overrides, load_config
from neurogenesis.data.multidomain import (
    multidomain_spec,
    multidomain_train_batch,
    sample_multidomain_batch,
)
from neurogenesis.data.synthetic import synthetic_train_batch
from neurogenesis.model import (
    HippocampalRouter,
    MLPRouter,
    MoELM,
    TransformerLM,
    count_expert_params,
    make_expert,
)
from neurogenesis.moe import (
    MoEManager,
    evaluate_model,
    expert_domain_matrix,
    expert_feasibility,
    load_moe_checkpoint,
    relative_improvement,
    routing_stats,
    save_moe_checkpoint,
    train_expert,
    train_router,
)
from neurogenesis.proposer import Proposal
from neurogenesis.seeding import set_seed

ROOT = Path(__file__).resolve().parent.parent
QUIET = lambda *a, **k: None  # noqa: E731


def make_cfg(**moe_overrides) -> Config:
    moe = dict(
        enabled=True,
        depths=[-1],
        allowed_kinds=["transformer_layer", "adapter", "memory_layer"],
        initial_kinds=["adapter"],
        adapter_hidden=16,
        memory_n_slots=4,
        memory_d_mem=8,
        router="hippocampal",
        router_d_h=16,
        router_n_assoc=4,
        balance_weight=0.1,
        max_experts=2,
        max_new_params=50000,
        max_rounds=1,
        train_steps=3,
        batch_size=8,
        seq_len=8,
        lr=0.01,
        warmup_steps=1,
        min_lr_ratio=0.5,
        weight_decay=0.0,
        grad_clip=1.0,
        router_steps=3,
        router_lr=0.01,
        router_warmup_steps=1,
        min_relative_improvement=0.001,
        eval_windows=4,
        seed=0,
        probe_batch_size=4,
        probe_seq_len=8,
        kind_prior={"adapter": 1.0, "memory_layer": 0.7, "transformer_layer": 0.5},
    )
    moe.update(moe_overrides)
    return Config.from_dict(
        {
            "model": {
                "vocab_size": 20,
                "d_model": 32,
                "n_layers": 3,
                "n_heads": 4,
                "d_ff": 64,
                "max_seq_len": 16,
                "tie_weights": True,
            },
            "moe": moe,
            "data": {
                "source": "multidomain",
                "multidomain_keys": 8,
                "multidomain_pairs": 3,
                "multidomain_domains": ["recall", "first", "repeat"],
                "multidomain_eval_samples": 32,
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


def synthetic_cfg(**moe_overrides) -> Config:
    cfg = make_cfg(**moe_overrides)
    data = cfg.to_dict()
    data["model"]["vocab_size"] = 18
    data["data"] = {
        "source": "synthetic",
        "synthetic_keys": 8,
        "synthetic_pairs": 3,
        "synthetic_eval_samples": 32,
    }
    return Config.from_dict(data).validate()


class TestMoEConfigAndData(unittest.TestCase):
    def test_config_validation(self):
        cfg = make_cfg()
        self.assertTrue(cfg.moe.enabled)
        with self.assertRaises(ValueError):
            make_cfg(depths=[3]).validate()
        with self.assertRaises(ValueError):
            make_cfg(depths=[-1, -1]).validate()
        with self.assertRaises(ValueError):
            make_cfg(allowed_kinds=["bogus"]).validate()
        with self.assertRaises(ValueError):
            make_cfg(initial_kinds=["memory_layer"], allowed_kinds=["adapter"]).validate()
        with self.assertRaises(ValueError):
            make_cfg(router="nope").validate()
        with self.assertRaises(ValueError):
            make_cfg(router="hippocampal", router_n_assoc=0).validate()
        with self.assertRaises(ValueError):
            make_cfg(max_experts=0, initial_kinds=["adapter"]).validate()
        with self.assertRaises(ValueError):
            make_cfg(train_steps=2, warmup_steps=5).validate()
        with self.assertRaises(ValueError):
            make_cfg(balance_weight=-1.0).validate()

    def test_config_rejects_combining_with_other_plastic_systems(self):
        for section, field in (
            ("memory", "enabled"),
            ("hippocampus", "enabled"),
            ("fast_weights", "enabled"),
            ("structural", "enabled"),
        ):
            data = make_cfg().to_dict()
            data[section][field] = True
            if section == "structural":
                data["structural"]["type_prior"] = {
                    "transformer_layer": 1.0,
                    "adapter": 0.7,
                    "memory_layer": 0.5,
                }
            with self.assertRaises(ValueError):
                Config.from_dict(data).validate()

    def test_multidomain_config_and_unknown_domain(self):
        bad_model = make_cfg().to_dict()
        bad_model["model"]["vocab_size"] = 18
        with self.assertRaises(ValueError):
            Config.from_dict(bad_model).validate()
        bad_data = make_cfg().to_dict()
        bad_data["data"]["multidomain_domains"] = ["recall", "nope"]
        with self.assertRaises(ValueError):
            Config.from_dict(bad_data)

    def test_multidomain_batch_labels_and_determinism(self):
        cfg = make_cfg()
        x1, y1, d1 = multidomain_train_batch(cfg.data, 16, seed=3, step=5)
        x2, y2, d2 = multidomain_train_batch(cfg.data, 16, seed=3, step=5)
        self.assertTrue(torch.equal(x1, x2))
        self.assertTrue(torch.equal(y1, y2))
        self.assertTrue(torch.equal(d1, d2))
        spec = multidomain_spec(cfg.data)
        k, n = spec["n_keys"], spec["n_pairs"]
        self.assertEqual(x1.shape, (16, 2 * n + 2))
        self.assertEqual(spec["vocab_size"], 20)
        # Verify the rule encoded by the marker / answer for each example.
        for row in range(x1.size(0)):
            tokens = x1[row].tolist()
            keys = tokens[0 : 2 * n : 2]
            values = tokens[1 : 2 * n : 2]
            marker, query = tokens[-2], tokens[-1]
            self.assertIn(query, keys)
            slot = keys.index(query)
            if marker == 2 * k:  # recall
                self.assertEqual(int(y1[row]), values[slot])
            elif marker == 2 * k + 1:  # first
                self.assertEqual(int(y1[row]), values[0])
            else:  # repeat
                self.assertEqual(marker, 2 * k + 2)
                self.assertEqual(int(y1[row]), query)

    def test_multidomain_domain_subset(self):
        cfg = make_cfg()
        x, y, d = multidomain_train_batch(cfg.data, 12, seed=0, step=1, domains=["first"])
        self.assertTrue(torch.all(d == 1))
        self.assertTrue(torch.all(x[:, -2] == 17))


class TestMoEModel(unittest.TestCase):
    def setUp(self):
        set_seed(0)
        self.cfg = make_cfg()
        self.anchor = TransformerLM(self.cfg.model).eval()
        self.anchor_sd = {k: v.detach().clone() for k, v in self.anchor.state_dict().items()}

    def _model(self, cfg=None):
        cfg = cfg or self.cfg
        model = MoELM(cfg.model, cfg.moe).eval()
        model.load_cortex_state_dict({k: v.clone() for k, v in self.anchor_sd.items()})
        return model

    def test_all_expert_kinds_identity_at_init_and_insertion(self):
        idx = torch.randint(0, 20, (2, 8))
        with torch.no_grad():
            anchor_logits = self.anchor(idx)
        for kind in ("transformer_layer", "adapter", "memory_layer"):
            cfg = make_cfg(initial_kinds=[kind])
            model = self._model(cfg)
            with torch.no_grad():
                self.assertTrue(torch.equal(model(idx), anchor_logits), kind)
            eid = model.add_expert("d-1", "transformer_layer")
            with torch.no_grad():
                self.assertTrue(torch.equal(model(idx), anchor_logits), f"insert {kind}")
            model.remove_expert("d-1", eid)

    def test_identity_when_inserting_after_training_existing_expert(self):
        cfg = make_cfg(train_steps=4)
        model = self._model(cfg)
        train_expert(model, "d-1", "e0", cfg, None, "cpu", seed_offset=0)
        idx = torch.randint(0, 20, (2, 8))
        with torch.no_grad():
            before = model(idx)
        new_id = model.add_expert("d-1", "adapter")
        with torch.no_grad():
            after = model(idx)
        self.assertTrue(torch.equal(before, after))
        model.remove_expert("d-1", new_id)
        with torch.no_grad():
            self.assertTrue(torch.equal(model(idx), before))

    def test_architecture_round_trip_and_validation(self):
        model = self._model()
        model.add_expert("d-1", "transformer_layer")
        arch = model.architecture()
        self.assertEqual([e["id"] for e in arch["layers"]["d-1"]["experts"]], ["e0", "e1"])
        rebuilt = MoELM.from_architecture(self.cfg.model, self.cfg.moe, arch)
        rebuilt.load_state_dict(model.state_dict(), strict=True)
        idx = torch.randint(0, 20, (2, 8))
        with torch.no_grad():
            self.assertTrue(torch.equal(model(idx), rebuilt(idx)))
        with self.assertRaises(ValueError):
            MoELM.from_architecture(self.cfg.model, self.cfg.moe, {"layers": {}})
        with self.assertRaises(ValueError):
            MoELM.from_architecture(
                self.cfg.model,
                self.cfg.moe,
                {"layers": {"d-1": {"experts": [{"id": "e0", "kind": "bogus"}]}}},
            )
        with self.assertRaises(ValueError):
            MoELM.from_architecture(
                self.cfg.model,
                self.cfg.moe,
                {"layers": {"d-1": {"experts": []}}},
            )

    def test_router_types_and_gates(self):
        model = self._model()
        layer = model.moe["d-1"]
        self.assertIsInstance(layer.router, HippocampalRouter)
        idx = torch.randint(0, 20, (2, 8))
        model(idx)
        self.assertEqual(layer.router.last_query.shape, (2, 8, 16))
        self.assertEqual(layer.router.last_relationship_weights.shape, (2, 8, 1))
        summary = layer.router.relationship_summary()
        self.assertEqual(summary["tap_depths"], [-1])
        self.assertIn("mean_weights", summary)
        gates = model.last_routing["d-1"]["gates"]
        self.assertEqual(tuple(gates.shape), (2, 8, 1))
        cfg_mlp = make_cfg(router="mlp")
        mlp = self._model(cfg_mlp)
        self.assertIsInstance(mlp.moe["d-1"].router, MLPRouter)
        mlp(idx)
        self.assertEqual(mlp.last_routing["d-1"]["gates"].shape, (2, 8, 1))
        self.assertGreaterEqual(float(mlp.last_aux_loss.item()), 0.0)

    def test_router_preserves_tap_signal_and_gradients_with_zero_assoc_values(self):
        router = HippocampalRouter(self.cfg.model, self.cfg.moe, [-1]).eval()
        router.add_expert("e0", replay_head=False)
        with torch.no_grad():
            router.hippocampus.assoc_values.zero_()

        taps = torch.randn(2, 8, self.cfg.model.d_model)
        logits = router.route(torch.zeros_like(taps), {-1: taps}, ["e0"])
        self.assertFalse(torch.allclose(router.last_query[0], router.last_query[1]))
        self.assertFalse(torch.allclose(logits[0], logits[1]))

        logits.sum().backward()
        grad = router.hippocampus.tap_proj[0].weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.norm().item(), 0.0)

    def test_forced_gate_mask_at_both_boundaries(self):
        cfg = make_cfg(depths=[-1, 0], initial_kinds=["adapter", "memory_layer"])
        model = self._model(cfg)
        idx = torch.randint(0, 20, (2, 4))
        mask = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1]])
        model.set_routing_override({"d-1": "e1", "d0": "e0"})
        model.set_forced_gate_mask(mask)
        model(idx)
        for lid, selected in (("d-1", 1), ("d0", 0)):
            gates = model.last_routing[lid]["gates"]
            self.assertTrue(torch.equal(gates[..., selected], mask))
            self.assertEqual(gates[..., 1 - selected].count_nonzero().item(), 0)
        with self.assertRaises(ValueError):
            model.set_forced_gate_mask(mask.unsqueeze(-1))
        for wrong in (mask[:1], mask[:, :1]):
            model.set_forced_gate_mask(wrong)
            with self.assertRaises(ValueError):
                model(idx)
        model.clear_routing_override()
        self.assertIsNone(model._forced_gate_mask)

    def test_forced_expert_and_overrides(self):
        cfg = make_cfg(initial_kinds=["adapter", "memory_layer"])
        model = self._model(cfg)
        idx = torch.randint(0, 20, (2, 8))
        model.set_routing_override({"d-1": "e1"})
        model(idx)
        gates = model.last_routing["d-1"]["gates"]
        self.assertTrue(torch.equal(gates[..., 0], torch.zeros_like(gates[..., 0])))
        self.assertTrue(torch.equal(gates[..., 1], torch.ones_like(gates[..., 1])))
        model.clear_routing_override()
        with self.assertRaises(KeyError):
            model.set_routing_override({"d-1": "e9"})
        with self.assertRaises(KeyError):
            model.set_routing_override({"d9": "e0"})
        with self.assertRaises(KeyError):
            model(idx, force_experts={"d-1": "nope"})

    def test_load_cortex_state_dict_rejects_mismatch(self):
        model = self._model()
        bad = {k: v.clone() for k, v in self.anchor_sd.items()}
        bad.pop(next(iter(bad)))
        with self.assertRaises(ValueError):
            model.load_cortex_state_dict(bad)
        bad2 = {k: v.clone() for k, v in self.anchor_sd.items()}
        key = next(iter(bad2))
        bad2[key] = torch.zeros_like(bad2[key])
        bad2["unexpected"] = torch.zeros(1)
        with self.assertRaises(ValueError):
            model.load_cortex_state_dict(bad2)

    def test_expert_factory_params_positive(self):
        for kind in ("adapter", "memory_layer", "transformer_layer"):
            self.assertGreater(count_expert_params(make_expert(kind, self.cfg.model, self.cfg.moe)), 0)

    def test_multi_depth_model(self):
        cfg = make_cfg(depths=[-1, 1], initial_kinds=["adapter"], max_experts=1)
        model = self._model(cfg)
        idx = torch.randint(0, 20, (2, 8))
        logits = model(idx)
        self.assertEqual(tuple(logits.shape), (2, 8, 20))
        self.assertEqual(set(model.last_routing), {"d-1", "d1"})
        self.assertEqual(model.moe["d1"].router.tap_depths, [-1, 0, 1])
        with self.assertRaises(KeyError):
            model.remove_expert("d9", "e0")


class TestTrainingAndDiagnostics(unittest.TestCase):
    def setUp(self):
        set_seed(0)
        self.cfg = make_cfg(initial_kinds=["adapter", "memory_layer"])
        self.model = MoELM(self.cfg.model, self.cfg.moe).eval()
        self.model.load_cortex_state_dict(TransformerLM(self.cfg.model).state_dict())

    def test_train_expert_changes_only_selected_expert(self):
        before = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        cortex_digest = state_dict_digest(self.model.cortex)
        other_digest = state_dict_digest(self.model.moe["d-1"].experts["e1"])
        router_digest = state_dict_digest(self.model.moe["d-1"].router)
        info = train_expert(self.model, "d-1", "e0", self.cfg, None, "cpu", seed_offset=1, force_gate=True)
        self.assertEqual(info["steps"], self.cfg.moe.train_steps)
        self.assertEqual(state_dict_digest(self.model.cortex), cortex_digest)
        self.assertEqual(state_dict_digest(self.model.moe["d-1"].experts["e1"]), other_digest)
        self.assertEqual(state_dict_digest(self.model.moe["d-1"].router), router_digest)
        after = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        changed = [k for k in before if not torch.equal(before[k], after[k])]
        self.assertTrue(changed)
        self.assertTrue(all(".experts.e0." in k for k in changed), changed)

    def test_train_expert_repeats_causal_masks_and_restores_override(self):
        initial = {k: v.clone() for k, v in self.model.state_dict().items()}
        previous = torch.ones(1, 1)
        self.model.set_routing_override({"d-1": "e1"})
        self.model.set_forced_gate_mask(previous)

        def run():
            self.model.load_state_dict(initial)
            masks = []
            with self.model.moe["d-1"].register_forward_hook(
                lambda layer, args, output: masks.append(layer.last_gates[..., 0].clone())
            ):
                info = train_expert(self.model, "d-1", "e0", self.cfg, seed_offset=7, force_gate=True)
            self.assertIs(self.model._forced_gate_mask, previous)
            self.assertEqual(self.model._routing_override, {"d-1": "e1"})
            return info, torch.stack(masks), state_dict_digest(self.model)

        first, masks, digest = run()
        second, repeated, repeated_digest = run()
        self.assertEqual(first, second)
        self.assertEqual(digest, repeated_digest)
        self.assertTrue(torch.equal(masks, repeated))
        self.assertTrue((masks[..., 0] == 0).any())
        self.assertTrue((masks[..., 0] == 1).any())
        self.assertTrue((masks[..., -1] == 1).all())
        self.assertTrue((masks.diff(dim=-1) >= 0).all())
        self.assertFalse(torch.equal(masks[0], masks[1]))

    def test_train_expert_actual_gate_keeps_router_frozen(self):
        router_digest = state_dict_digest(self.model.moe["d-1"].router)
        info = train_expert(self.model, "d-1", "e0", self.cfg, None, "cpu", force_gate=False)
        self.assertEqual(info["trainable_params"], count_expert_params(self.model.moe["d-1"].experts["e0"]))
        self.assertEqual(state_dict_digest(self.model.moe["d-1"].router), router_digest)

    def test_train_router_changes_only_router(self):
        cortex_digest = state_dict_digest(self.model.cortex)
        expert_digest = state_dict_digest(self.model.moe["d-1"].experts)
        info = train_router(self.model, self.cfg, None, "cpu", seed_offset=0)
        self.assertEqual(info["steps"], self.cfg.moe.router_steps)
        self.assertEqual(state_dict_digest(self.model.cortex), cortex_digest)
        self.assertEqual(state_dict_digest(self.model.moe["d-1"].experts), expert_digest)
        self.assertGreater(info["trainable_params"], 0)

    def test_evaluate_and_diagnostics_multidomain(self):
        val = evaluate_model(self.model, self.cfg, None, "cpu")
        self.assertEqual(val["direction"], "higher")
        self.assertEqual(set(val["raw"]["per_domain"]), {"recall", "first", "repeat"})
        mat = expert_domain_matrix(self.model, self.cfg, device="cpu")
        self.assertEqual(set(mat["d-1"]), {"e0", "e1"})
        self.assertEqual(mat["d-1"]["e1"]["kind"], "memory_layer")
        self.assertIsNone(self.model._routing_override)
        stats = routing_stats(self.model, self.cfg, device="cpu", batch_size=8, n_batches=1)
        info = stats["d-1"]
        self.assertEqual(info["expert_order"], ["e0", "e1"])
        for dom in ("recall", "first", "repeat"):
            share = info["per_domain"][dom]["argmax_share"]
            self.assertAlmostEqual(sum(share.values()), 1.0, places=5)
            self.assertEqual(info["per_domain"][dom]["samples"], 8)
            self.assertIn("mean_active_experts", info["per_domain"][dom])
        self.assertEqual(info["tap_depths"], [-1])

    def test_routing_stats_requires_multidomain(self):
        cfg = synthetic_cfg()
        model = MoELM(cfg.model, cfg.moe)
        with self.assertRaises(ValueError):
            routing_stats(model, cfg, device="cpu")

    def test_evaluate_synthetic_direction(self):
        cfg = synthetic_cfg()
        model = MoELM(cfg.model, cfg.moe).eval()
        val = evaluate_model(model, cfg, None, "cpu")
        self.assertEqual(val["direction"], "higher")
        self.assertIn("accuracy", val["raw"])

    def test_relative_improvement(self):
        self.assertAlmostEqual(relative_improvement(2.0, 1.5, "lower"), 0.25)
        self.assertAlmostEqual(relative_improvement(0.5, 0.75, "higher"), 0.5)
        with self.assertRaises(ValueError):
            relative_improvement(1.0, 1.0, "sideways")


class TestFeasibilityAndManager(unittest.TestCase):
    def setUp(self):
        set_seed(0)
        self.cfg = synthetic_cfg(initial_kinds=["adapter"], max_experts=2, train_steps=3)
        self.model = MoELM(self.cfg.model, self.cfg.moe).eval()
        self.model.load_cortex_state_dict(TransformerLM(self.cfg.model).state_dict())
        self.tmpdir = Path(tempfile.mkdtemp(prefix="ng_moe_"))

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _proposal(self, kind="adapter", depth=-1):
        return Proposal(
            module_type=kind,
            after_base_depth=depth,
            score=1.0,
            demand=1.0,
            rationale={},
        )

    def test_feasibility_constraints(self):
        cfg = synthetic_cfg(initial_kinds=["adapter"], max_experts=1, allowed_kinds=["adapter"])
        model = MoELM(cfg.model, cfg.moe)
        self.assertIn("max_experts", expert_feasibility(model, cfg, self._proposal("adapter", -1)))
        cfg_allowed = apply_overrides(self.cfg, ["moe.allowed_kinds=[adapter]"])
        self.assertIn("not in allowed_kinds", expert_feasibility(self.model, cfg_allowed, self._proposal("memory_layer", -1)))
        self.assertIn("depth", expert_feasibility(model, self.cfg, self._proposal("adapter", 0)))
        self.assertIsNone(expert_feasibility(self.model, self.cfg, self._proposal("adapter", -1)))
        small_budget = apply_overrides(self.cfg, ["moe.max_new_params=1"])
        self.assertIn("max_new_params", expert_feasibility(self.model, small_budget, self._proposal("adapter", -1)))

    def test_manager_accepts_identity_preserving_expert_and_saves_checkpoint(self):
        manager = MoEManager(
            self.model,
            self.cfg,
            device="cpu",
            log=QUIET,
            evaluate_fn=lambda m: {
                "score": 1.0 + len(m.moe["d-1"].experts),
                "direction": "higher",
                "raw": {"n": len(m.moe["d-1"].experts)},
            },
        )
        manager.set_checkpoint_dir(self.tmpdir / "ckpt")
        records = manager.run()
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertTrue(rec.accepted)
        self.assertTrue(rec.identity_preserved)
        self.assertTrue(rec.cortex_intact)
        self.assertTrue(rec.frozen_intact)
        self.assertIsNotNone(rec.checkpoint)
        self.assertEqual(rec.kind, "adapter")
        self.assertEqual(rec.layer_id, "d-1")
        self.assertEqual(rec.expert_id, "e1")
        self.assertEqual(len(manager.model.moe["d-1"].experts), 2)
        self.assertTrue(Path(rec.checkpoint).is_dir())
        summary = manager.summary()
        self.assertEqual(summary["accepted"], 1)
        self.assertEqual(summary["experts"]["expert_params"], rec.params_new * 2)

    def test_manager_rejects_and_rolls_back_exactly(self):
        manager = MoEManager(
            self.model,
            self.cfg,
            device="cpu",
            log=QUIET,
            evaluate_fn=lambda m: {"score": 1.0, "direction": "higher", "raw": {}},
        )
        manager.set_checkpoint_dir(self.tmpdir / "ckpt")
        digest_before = state_dict_digest(manager.model)
        arch_before = manager.current_architecture()
        rec = manager.validate_proposal(self._proposal("adapter", -1))
        self.assertFalse(rec.accepted)
        self.assertTrue(rec.rolled_back)
        self.assertTrue(rec.rolled_back_digest_equal)
        self.assertEqual(state_dict_digest(manager.model), digest_before)
        self.assertEqual(manager.current_architecture(), arch_before)
        self.assertEqual(len(manager.model.moe["d-1"].experts), 1)

    def test_manager_infeasible_proposal_recorded(self):
        manager = MoEManager(self.model, self.cfg, device="cpu", log=QUIET)
        rec = manager.validate_proposal(self._proposal("memory_layer", 0))
        self.assertFalse(rec.accepted)
        self.assertIn("infeasible", rec.reason)
        self.assertFalse(rec.rolled_back)

    def test_checkpoint_save_load_roundtrip_and_restore(self):
        cfg = synthetic_cfg(initial_kinds=["adapter"], max_experts=3, train_steps=3)
        model = MoELM(cfg.model, cfg.moe).eval()
        model.load_cortex_state_dict(TransformerLM(cfg.model).state_dict())
        model.add_expert("d-1", "adapter")
        idx = torch.randint(0, cfg.model.vocab_size, (2, 8))
        ckpt = self.tmpdir / "moe_ckpt"
        save_moe_checkpoint(ckpt, model, cfg, step=1, metrics={"acc": 0.5})
        loaded, meta = load_moe_checkpoint(ckpt, cfg)
        self.assertEqual(meta["kind"], "moe")
        self.assertEqual(loaded.architecture(), model.architecture())
        with torch.no_grad():
            self.assertTrue(torch.equal(loaded(idx), model(idx)))
        with self.assertRaises(ValueError):
            load_moe_checkpoint(ckpt, synthetic_cfg(initial_kinds=["adapter"], max_experts=3, train_steps=4))
        # Restore through the manager back to this saved architecture.
        manager = MoEManager(
            model,
            cfg,
            device="cpu",
            log=QUIET,
            evaluate_fn=lambda m: {
                "score": 1.0 + len(m.moe["d-1"].experts),
                "direction": "higher",
                "raw": {},
            },
        )
        manager.set_checkpoint_dir(self.tmpdir / "ckpt")
        expected_arch = model.architecture()
        rec = manager.run()[0]
        self.assertTrue(rec.accepted)
        self.assertEqual(len(manager.model.moe["d-1"].experts), 3)
        restored = manager.restore(ckpt)
        self.assertEqual(restored.architecture(), expected_arch)
        self.assertEqual(len(restored.moe["d-1"].experts), 2)
        # wrong kind rejected
        from neurogenesis.checkpoint import save_checkpoint

        bad = self.tmpdir / "bad"
        save_checkpoint(bad, model=model.cortex, config=cfg, kind="baseline", step=0, tokens_seen=0)
        with self.assertRaises(ValueError):
            load_moe_checkpoint(bad, cfg)

    def test_manager_unreachable_budget_stops(self):
        cfg = apply_overrides(self.cfg, ["moe.max_experts=1"])
        manager = MoEManager(self.model, cfg, device="cpu", log=QUIET)
        records = manager.run()
        self.assertEqual(records, [])


if __name__ == "__main__":
    unittest.main()

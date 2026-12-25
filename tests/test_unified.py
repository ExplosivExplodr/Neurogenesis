"""Integration tests for Phase 6.1 UnifiedLM + reasoning/length-gen/text MoE extensions."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from neurogenesis.config import (
    Config,
    ContinualConfig,
    DataConfig,
    FastWeightsConfig,
    HippocampusConfig,
    MemoryConfig,
    MoEConfig,
    ModelConfig,
    StructuralConfig,
    TrainConfig,
    UnifiedConfig,
)
from neurogenesis.data.episodic import sample_episodic_streams
from neurogenesis.data.multidomain import (
    expected_multidomain_answers,
    multidomain_train_batch,
    verify_multidomain_batch,
)
from neurogenesis.eval import evaluate_episodic
from neurogenesis.model.idea_context_limit import CONTEXT_GAIN, CONTEXT_LIMIT, ContextLimitAdapter
from neurogenesis.model.idea_monotone_read import MonotoneSelfAttention
from neurogenesis.model.idea_prefix_logits import LOGIT_LIMIT
from neurogenesis.model.idea_transition import TransitionRead
from neurogenesis.model.moe import MoELM
from neurogenesis.model.structural import ExpandableBlock, ResidualAdapter, make_structural_module
from neurogenesis.model.transformer import CausalSelfAttention
from neurogenesis.model.unified import UnifiedLM
from neurogenesis.moe import MoEManager, train_expert, train_router
from neurogenesis.structural import Proposal
from neurogenesis.train import build_model, episodic_step_loss
from neurogenesis.unified import (
    evaluate_model,
    load_unified_checkpoint,
    save_unified_checkpoint,
    slow_adapter_contribution,
    train_fast_weights,
    train_hippocampus_feedback,
    train_memory_layers,
    train_slow_adapter,
)


def make_unified_cfg(
    *,
    depths: list[int] | None = None,
    initial_kinds: list[str] | None = None,
    all_subsystems: bool = True,
    source: str = "multidomain",
) -> Config:
    if source == "episodic":
        vocab_size = 8 + 8 + 1
        data = DataConfig(
            source="episodic",
            episodic_keys=8,
            episodic_values=8,
            episodic_pairs=2,
            episodic_eval_streams=8,
        )
    else:
        vocab_size = 2 * 6 + 4
        data = DataConfig(
            source="multidomain",
            multidomain_keys=6,
            multidomain_pairs=3,
            multidomain_eval_samples=32,
        )
    mcfg = ModelConfig(
        vocab_size=vocab_size,
        d_model=16,
        n_layers=2,
        n_heads=4,
        d_ff=32,
        max_seq_len=32,
        dropout=0.0,
    )
    return Config(
        model=mcfg,
        memory=MemoryConfig(enabled=all_subsystems, depths=[0], n_slots=4, d_mem=8, gate_init=0.0),
        hippocampus=HippocampusConfig(
            enabled=all_subsystems,
            tap_depths=[0, 1],
            d_h=16,
            n_slots=4,
            n_assoc=4,
            use_episodic=True,
            use_associative=True,
            gate_init=0.0,
        ),
        fast_weights=FastWeightsConfig(
            enabled=all_subsystems, depths=[0], d_k=8, decay_init=0.9, gate_init=0.0
        ),
        structural=StructuralConfig(
            enabled=all_subsystems, adapter_hidden=8, memory_n_slots=4, memory_d_mem=8, seq_len=16
        ),
        moe=MoEConfig(
            enabled=True,
            depths=list(depths) if depths is not None else [-1, 0],
            initial_kinds=list(initial_kinds) if initial_kinds is not None else ["transformer_layer"],
            allowed_kinds=["adapter", "memory_layer", "transformer_layer"],
            max_experts=4,
            router="hippocampal",
            router_d_h=16,
            router_n_assoc=4,
            adapter_hidden=8,
            memory_n_slots=4,
            memory_d_mem=8,
            train_steps=4,
            router_steps=4,
            router_warmup_steps=1,
            batch_size=8,
            seq_len=16,
            warmup_steps=1,
            min_relative_improvement=0.0,
        ),
        unified=UnifiedConfig(enabled=True, slow_pathway="structural"),
        data=data,
        train=TrainConfig(
            steps=10,
            batch_size=8,
            seq_len=2 if source == "episodic" else 16,
            warmup_steps=2,
            eval_every=5,
            log_every=5,
            save_every=10,
        ),
        continual=ContinualConfig(
            method="ewc_replay",
            steps_per_session=4,
            batch_size=8,
            lr=1e-3,
            warmup_steps=1,
            ewc_lambda=10.0,
            l2sp_lambda=1.0,
        ),
    ).validate()


class TestUnifiedIntegration(unittest.TestCase):
    def test_unified_moe_only_matches_moelm_bitwise(self):
        cfg = make_unified_cfg(
            depths=[-1, 0],
            initial_kinds=["transformer_layer", "adapter"],
            all_subsystems=False,
        )
        torch.manual_seed(7)
        moe_model = MoELM(cfg.model, cfg.moe).eval()
        unified = UnifiedLM(cfg).eval()
        unified.load_state_dict(moe_model.state_dict(), strict=True)

        idx = torch.randint(0, cfg.model.vocab_size, (3, 10))
        mask = torch.tensor(
            [[0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]] * 3, dtype=torch.float32
        )
        with torch.no_grad():
            self.assertTrue(torch.equal(moe_model(idx), unified(idx)))

            # Perturb ContextLimitAdapter readout bias so logit_deltas are non-zero.
            for m in (moe_model, unified):
                adapter = m.moe["d0"].experts["e1"]
                self.assertIsInstance(adapter, ContextLimitAdapter)
                adapter.logit_readout.bias.fill_(0.25)
                adapter.logit_readout.weight.fill_(0.05)

            self.assertTrue(torch.equal(moe_model(idx), unified(idx)))

            # Verify forced expert + onset mask parity.
            forced = {"d-1": "e0", "d0": "e1"}
            moe_model.set_forced_gate_mask(mask)
            unified.set_forced_gate_mask(mask)
            self.assertTrue(
                torch.equal(
                    moe_model(idx, force_experts=forced),
                    unified(idx, force_experts=forced),
                )
            )
            moe_model.clear_routing_override()
            unified.clear_routing_override()

    def test_all_subsystems_identity_logit_deltas_and_multi_depth_checkpoint(self):
        cfg = make_unified_cfg(depths=[-1, 0], initial_kinds=["transformer_layer"], all_subsystems=True)
        model = build_model(cfg).eval()
        self.assertIsInstance(model, UnifiedLM)

        # Verify default MoE transformer experts carry MonotoneSelfAttention + TransitionRead.
        for lid in ("d-1", "d0"):
            expert = model.moe[lid].experts["e0"]
            self.assertIsInstance(expert, ExpandableBlock)
            self.assertIsInstance(expert.attn, MonotoneSelfAttention)
            self.assertIsInstance(expert.successor, TransitionRead)

        idx = torch.randint(0, cfg.model.vocab_size, (2, 10))
        with torch.no_grad():
            base_logits = model(idx)
            # Identity-preserving structural extra + MoE adapter insertion.
            adapter_extra = make_structural_module("adapter", cfg.model, cfg.structural)
            model.insert_module("m0", "adapter", adapter_extra, after_base_depth=0)
            eid = model.add_expert("d0", "adapter", replay_head=True)
            self.assertIsInstance(model.moe["d0"].experts[eid], ContextLimitAdapter)
            self.assertTrue(torch.equal(base_logits, model(idx)))

            # Non-zero ContextLimitAdapter bias affects UnifiedLM logits via forced gate mask.
            mask = torch.tensor([[0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]] * 2)
            model.set_forced_gate_mask(mask)
            forced = {"d0": eid}
            before_bias = model(idx, force_experts=forced)
            bias_val = 0.2
            model.moe["d0"].experts[eid].logit_readout.bias[3] = bias_val
            after_bias = model(idx, force_experts=forced)
            expected = before_bias.clone()
            expected[..., 3] += mask * LOGIT_LIMIT * torch.tanh(torch.tensor(bias_val / LOGIT_LIMIT))
            torch.testing.assert_close(after_bias, expected, atol=1e-5, rtol=1e-5)
            model.clear_routing_override()

            # Architecture metadata captures all expert flags across multiple depths.
            arch = model.architecture()
            self.assertTrue(arch["moe"]["d-1"]["experts"][0]["monotone_read"])
            self.assertTrue(arch["moe"]["d-1"]["experts"][0]["successor_read"])
            self.assertTrue(arch["moe"]["d-1"]["experts"][0]["source_read"])
            ad_spec = arch["moe"]["d0"]["experts"][1]
            self.assertTrue(ad_spec["replay_head"])
            self.assertTrue(ad_spec["prefix_logits"])
            self.assertEqual(ad_spec["context_limit"], CONTEXT_LIMIT)
            self.assertEqual(ad_spec["context_gain"], CONTEXT_GAIN)

            # Save & reload unified checkpoint (including multi-depth e0/e0 + episodic state).
            model.reset_episodic(2)
            model.write_experiences(torch.randn(2, 2, 16), torch.randn(2, 2, 16))
            with tempfile.TemporaryDirectory() as tmp:
                ckpt = Path(tmp) / "unified.pt"
                save_unified_checkpoint(ckpt, model, cfg, step=3, include_episodic=True)
                reloaded, meta = load_unified_checkpoint(ckpt, cfg)
                reloaded.eval()
                self.assertEqual(meta["step"], 3)
                self.assertEqual(reloaded.architecture(), arch)
                self.assertTrue(torch.equal(model(idx), reloaded(idx)))
                self.assertIsNotNone(reloaded.hippocampus.episodic_state())
                model.clear_episodic()
                reloaded.clear_episodic()

        # Legacy unified architecture (no extra flags) rebuilds plain experts cleanly.
        legacy_arch = {
            "stack": ["base:0", "base:1"],
            "extras": {},
            "moe": {
                "d-1": {"depth": -1, "experts": [{"id": "e0", "kind": "transformer_layer"}]},
                "d0": {"depth": 0, "experts": [{"id": "e0", "kind": "adapter"}]},
            },
        }
        legacy = UnifiedLM.from_architecture(cfg, legacy_arch)
        self.assertIs(type(legacy.moe["d-1"].experts["e0"].attn), CausalSelfAttention)
        self.assertIsNone(legacy.moe["d-1"].experts["e0"].successor)
        self.assertIs(type(legacy.moe["d0"].experts["e0"]), ResidualAdapter)

    def test_train_expert_router_and_isolated_subsystems_on_unified(self):
        cfg = make_unified_cfg(depths=[-1], initial_kinds=["transformer_layer"], all_subsystems=True)
        model = UnifiedLM(cfg)
        model.insert_module(
            "m0", "adapter", make_structural_module("adapter", cfg.model, cfg.structural), after_base_depth=0
        )

        # 1. train_expert with force_gate=True (exercises onset masking on UnifiedLM).
        cortex_before = {k: v.detach().clone() for k, v in model.cortex.state_dict().items()}
        info = train_expert(model, "d-1", "e0", cfg, domains=["recall"], force_gate=True)
        self.assertEqual(info["steps"], cfg.moe.train_steps)
        self.assertIsNone(model._routing_override)
        self.assertIsNone(model._forced_gate_mask)
        for k, v in model.cortex.state_dict().items():
            self.assertTrue(torch.equal(cortex_before[k], v))

        # 2. train_router + replay head on UnifiedLM.
        eid = model.add_expert("d-1", "transformer_layer", replay_head=True)
        rinfo = train_router(
            model, cfg, domains=["recall", "first"], replay_head=("d-1", eid, "first")
        )
        self.assertGreater(rinfo["trainable_params"], 0)

        # 3. Isolated Phase 1 / 2 / 3 / 4 adaptation helpers keep other subsystems frozen.
        moe_before = {k: v.detach().clone() for k, v in model.moe.state_dict().items()}
        fw_info = train_fast_weights(model, cfg, domains=["recall"], steps=2)
        self.assertEqual(fw_info["subsystem"], "fast_weights")
        mem_info = train_memory_layers(model, cfg, domains=["recall"], steps=2)
        self.assertEqual(mem_info["subsystem"], "memory")
        hipp_info = train_hippocampus_feedback(model, cfg, domains=["recall"], steps=2)
        self.assertEqual(hipp_info["subsystem"], "hippocampus")

        # 4. Slow adapter consolidation with EWC + L2-SP preserves routing override & computes finite Fisher.
        model.set_routing_override({"d-1": "e0"})
        slow1 = train_slow_adapter(
            model, "m0", cfg, target="recall", seen=["recall"], method="ewc", steps=3
        )
        self.assertEqual(model._routing_override, {"d-1": "e0"})
        self.assertIn("ewc_fisher", slow1["next_state"])
        for t in slow1["next_state"]["ewc_fisher"].values():
            self.assertTrue(torch.isfinite(t).all())
            self.assertGreaterEqual(float(t.min()), 0.0)
        slow2 = train_slow_adapter(
            model,
            "m0",
            cfg,
            target="first",
            seen=["recall", "first"],
            state=slow1["next_state"],
            method="ewc_replay",
            steps=3,
        )
        self.assertEqual(slow2["replay_domains"], ["recall", "first"])
        self.assertTrue(slow_adapter_contribution(model, "m0")["present"])
        model.clear_routing_override()

        # MoE weights must remain untouched by fast/memory/hippocampus/slow_adapter updates.
        for k, v in model.moe.state_dict().items():
            self.assertTrue(torch.equal(moe_before[k], v))

        # 5. MoEManager works end-to-end with UnifiedLM.
        with tempfile.TemporaryDirectory() as tmp:
            mgr = MoEManager(model, cfg, root=Path(tmp), log=lambda *_: None)
            mgr.cfg_checkpoint_dir = lambda: Path(tmp) / "ckpts"
            rec = mgr.validate_proposal(
                Proposal(
                    after_base_depth=-1,
                    module_type="adapter",
                    score=1.0,
                    demand=1.0,
                    rationale="test unified",
                )
            )
            self.assertIn(rec.accepted, (True, False))
            self.assertTrue(rec.identity_preserved)
            self.assertTrue(rec.frozen_intact)
            self.assertGreater(mgr.summary()["params_total"], 0)

    def test_multidomain_verification_and_episodic_unified(self):
        cfg = make_unified_cfg(depths=[-1], initial_kinds=["adapter"], all_subsystems=True, source="multidomain")
        x, y, _ = multidomain_train_batch(cfg.data, 16, seed=0, step=0)
        expected, valid = expected_multidomain_answers(x, cfg.data.multidomain_keys)
        self.assertTrue(valid.all())
        self.assertTrue(torch.equal(expected, y))
        mask, rejected = verify_multidomain_batch(x, y, cfg.data.multidomain_keys)
        self.assertEqual(rejected, 0)
        self.assertTrue(mask.all())

        bad_y = y.clone()
        bad_y[0] = (bad_y[0] + 1) % cfg.model.vocab_size
        mask2, rejected2 = verify_multidomain_batch(x, bad_y, cfg.data.multidomain_keys)
        self.assertEqual(rejected2, 1)
        self.assertFalse(bool(mask2[0]))

        # Episodic training step and evaluation on UnifiedLM.
        ep_cfg = make_unified_cfg(depths=[-1], initial_kinds=["adapter"], all_subsystems=True, source="episodic")
        ep_model = UnifiedLM(ep_cfg)
        gen = torch.Generator().manual_seed(0)
        batch = sample_episodic_streams(ep_cfg.data, 4, ep_cfg.data.episodic_pairs, gen)
        loss = episodic_step_loss(ep_model, ep_cfg.data, batch, torch.device("cpu"))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        ep_model.clear_episodic()

        ev = evaluate_episodic(
            ep_model, ep_cfg.data, n_streams=8, n_pairs=2, batch_size=4, device=torch.device("cpu"), seed=1
        )
        self.assertTrue(0.0 <= ev["accuracy"] <= 1.0)
        self.assertIsNone(ep_model.hippocampus.episodic_state())
        summary = evaluate_model(ep_model, ep_cfg)
        self.assertEqual(summary["direction"], "higher")


if __name__ == "__main__":
    unittest.main()

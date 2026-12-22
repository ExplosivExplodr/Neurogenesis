import unittest
from unittest.mock import patch

import torch

from neurogenesis.data.multidomain import multidomain_train_batch
from neurogenesis.model import MoELM
from neurogenesis.moe import train_expert, train_router
from scripts.run_phase6 import LAYER, KIND, experiment_config


class TestLearnedRouting(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.cfg = experiment_config(0, "adaptive", 48)
        self.cfg.moe.batch_size = 8
        self.model = MoELM(self.cfg.model, self.cfg.moe).eval()
        self.x, _, _ = multidomain_train_batch(self.cfg.data, 32, 71, 0)

    def test_closed_insertion_balance_and_causality(self):
        model = self.model
        before = model(self.x)
        aux = model.last_aux_loss.clone()
        eid = model.add_expert(LAYER, KIND, replay_head=True)
        self.assertTrue(torch.equal(before, model(self.x)))
        self.assertTrue(torch.equal(aux, model.last_aux_loss))
        gates = model.moe[LAYER].last_gates[..., -1]
        self.assertLess(float(gates.mean()), 0.001)
        model(self.x[:, :-2])
        torch.testing.assert_close(model.moe[LAYER].last_gates[..., -1], gates[:, :-2])
        restored = MoELM.from_architecture(self.cfg.model, self.cfg.moe, model.architecture())
        restored.load_state_dict(model.state_dict())
        restored.eval()(self.x)
        self.assertTrue(torch.equal(restored.moe[LAYER].last_gates[..., -1], gates))
        model.remove_expert(LAYER, eid)
        self.assertFalse(model.moe[LAYER].router.replay_heads)

    def test_only_new_key_and_bias_change(self):
        model = self.model
        eid = model.add_expert(LAYER, KIND, replay_head=True)
        original = {name: p.clone() for name, p in model.named_parameters()}
        head = (LAYER, eid, "repeat")
        with self.assertRaises(ValueError):
            train_router(model, self.cfg, domains=["repeat"], replay_head=head)
        info = train_router(model, self.cfg, domains=self.cfg.data.multidomain_domains,
                            replay_head=head)
        changed = {name for name, p in model.named_parameters() if not torch.equal(p, original[name])}
        self.assertEqual(changed, {f"moe.{LAYER}.router.expert_{k}.{eid}" for k in ("keys", "bias")})
        self.assertLess(info["loss_last"], info["loss_first"])
        x, _, ids = multidomain_train_batch(self.cfg.data, 128, 712, 3)
        model(x)
        gate = model.moe[LAYER].last_gates[:, -1, -1]
        self.assertGreater(gate[ids == 2].mean().item(), 0.9)
        self.assertLess(gate[ids != 2].mean().item(), 0.1)

    def test_streak_resets(self):
        scores = [{"per_domain": {"repeat": {"accuracy": v}}} for v in (1., .98, .99, 1., 1.)]
        with patch("neurogenesis.moe.evaluate_multidomain", side_effect=scores) as probe:
            result = train_expert(self.model, LAYER, "e0", self.cfg, domains=["repeat"],
                                  early_stop_seed=100)
        self.assertTrue(result["converged"])
        self.assertEqual(result["steps"], 50)
        self.assertEqual([c.kwargs["seed"] for c in probe.call_args_list], list(range(100, 105)))
        self.assertTrue(all(c.kwargs["n_samples"] == 512 for c in probe.call_args_list))

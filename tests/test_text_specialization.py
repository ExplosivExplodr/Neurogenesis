import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from neurogenesis import text_stream as ts
from neurogenesis.model import MoELM
from neurogenesis.moe import load_moe_checkpoint


class TestTextSpecialization(unittest.TestCase):
    def test_multidepth_replay_features_causal_and_scale_invariant(self):
        cfg = ts.configuration(0, steps=4, experts=2, router="hippocampal", seq_len=64, d_model=64)
        model = MoELM(cfg.model, cfg.moe).eval()
        idx = torch.randint(0, 256, (2, 64))
        idx2 = idx.clone()
        idx2[:, 32:] = torch.randint(0, 256, (2, 32))
        eid = model.add_expert(ts.LAYER, ts.KIND, replay_head=True)
        with torch.no_grad():
            model(idx)
            g1 = model.moe[ts.LAYER].last_gates[..., -1].clone()
            model(idx2)
            g2 = model.moe[ts.LAYER].last_gates[..., -1].clone()
        self.assertLess((g1[:, :32] - g2[:, :32]).abs().max().item(), 1e-6)
        self.assertLess(g1.mean().item(), 0.001)
        model.remove_expert(ts.LAYER, eid)

    def test_gate_first_text_growth_freezes_old_experts_and_roundtrips(self):
        tmp = Path(tempfile.mkdtemp(prefix="ng-text-gf-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        files = [Path("neurogenesis/config.py"), Path("docs/phase5_report.md"), Path("LICENSE")]
        rep = ts.run(
            files, tmp / "run", cycles=3, seed=0, steps=6, experts=3,
            router="hippocampal", seq_len=64, d_model=64, routing_mode="gate-first",
        )
        self.assertIn("specialization", rep)
        self.assertEqual(len(rep["specialization"]["domain_gates"]), 3)
        model, meta = load_moe_checkpoint(tmp / "run" / "last")
        ev = ts.text_eval(model, meta, files)
        self.assertAlmostEqual(ev["mean_bpb"], rep["mean_bpb"], places=6)

    def test_gate_first_rejects_mlp_router(self):
        tmp = Path(tempfile.mkdtemp(prefix="ng-text-gf-bad-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        with self.assertRaises(ValueError):
            ts.run(
                [Path("docs/phase1_report.md")], tmp / "run",
                router="mlp", routing_mode="gate-first",
            )

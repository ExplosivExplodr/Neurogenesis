"""Append one learned repeat expert to each saved 30-cycle Phase 6 model.

Run from repository root: python -m scripts.run_learned_routing
Requires the long and backtrack runs documented in docs/phase6_followup.md.
Outputs never replace the source checkpoints.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch

from neurogenesis.data.multidomain import sample_multidomain_batch, DOMAIN_INDEX
from scripts.run_phase6 import (
    Config, KIND, LAYER, MoELM, Proposal, choose_target, configure_determinism, decide,
    evaluate, expert_feasibility, load_moe_checkpoint, save_moe_checkpoint, set_seed,
    state_dict_digest, train_expert, train_router,
)


@torch.no_grad()
def gate_means(model, cfg, eid, domains, seed):
    """Use exactly the same examples as evaluate_multidomain, including batch size."""
    layer = model.moe[LAYER]
    idx = layer.expert_order.index(eid)
    means = {}
    for domain in domains:
        gen = torch.Generator().manual_seed(seed * 1009 + DOMAIN_INDEX[domain] * 7919 + 17)
        gates = []
        for offset in range(0, cfg.data.multidomain_eval_samples, 128):
            n = min(128, cfg.data.multidomain_eval_samples - offset)
            x, _, _ = sample_multidomain_batch(cfg.data, n, gen, [domain])
            model(x)
            gates.append(layer.last_gates[:, :, idx])
        values = torch.cat(gates)
        means[domain] = dict(all_tokens=values.mean().item(), answer=values[:, -1].mean().item())
    return means


def run_one(source, out):
    live, meta = load_moe_checkpoint(source)
    live.eval()
    cfg = Config.from_dict(meta["config"]).validate()
    state = meta["metrics"]
    history, protocol = state["history"], state["protocol"]
    domains = cfg.data.multidomain_domains
    valid, test = protocol["validation_seed"], protocol["test_seed"]
    digest = state_dict_digest(live)
    if len(history) != 30 or digest != history[-1]["digest"]:
        raise ValueError("expected the original 30-cycle checkpoint")
    target, _ = choose_target(live, cfg, history, protocol["policy"])
    if target != "repeat" or not {"recall", "first"}.issubset(domains):
        raise ValueError("expected a scheduled copy trial with old-domain replay")
    before = evaluate(live, cfg, domains, valid)
    set_seed(cfg.moe.seed + len(history) + 1)
    # Preserve every old expert, even a previously assigned but unsuccessful copy slot.
    old_limit = cfg.moe.max_experts
    cfg.moe.max_experts = max(old_limit, len(live.moe[LAYER].experts) + 1)
    cfg.moe.train_steps, cfg.moe.router_steps = 300, 240
    cfg.validate()
    candidate = MoELM.from_architecture(cfg.model, cfg.moe, live.architecture())
    candidate.load_state_dict(live.state_dict())
    reason = expert_feasibility(candidate, cfg, Proposal(KIND, -1, 0., 0., {"domain": target}))
    if reason:
        raise ValueError(reason)
    eid = candidate.add_expert(LAYER, KIND, replay_head=True)
    initial = {k: v.clone() for k, v in candidate.state_dict().items() if k not in live.state_dict()}
    offset = 100_000 + len(history) * (cfg.moe.train_steps + cfg.moe.router_steps)
    # Learn the gate first, then train and measure the specialist under live routing.
    router = train_router(candidate, cfg, domains=domains, seed_offset=offset + cfg.moe.train_steps,
                          replay_head=(LAYER, eid, target))
    expert_cfg = deepcopy(cfg)
    expert_cfg.moe.batch_size = 64
    expert = train_expert(candidate, LAYER, eid, expert_cfg, domains=[target], force_gate=False,
                          seed_offset=offset, early_stop_seed=73000)
    result = dict(source=str(source), digest=digest, expert=eid, training=expert, router=router,
                  old_limit=old_limit, limit=cfg.moe.max_experts, validation_before=before,
                  expert_batch_size=expert_cfg.moe.batch_size)
    attempts = []
    scales = (1., .5, .25, .125) if protocol.get("backtrack") else (1.,)
    if not expert["converged"]:
        reason, scales = "not_converged", ()
    for scale in scales:
        if scale < 1.:
            for name, tensor in candidate.state_dict().items():
                if name in initial and tensor.is_floating_point():
                    tensor.lerp_(initial[name], .5)
        after = evaluate(candidate, cfg, domains, valid)
        reason = decide(before, after, state["peaks"], target, cfg.moe.min_relative_improvement,
                        protocol["tolerance"])
        attempts.append(dict(scale=scale, reason=reason, validation=after))
        if reason in ("accepted", "nonfinite"):
            break
    weights = candidate.state_dict()
    if state_dict_digest(live) != digest or any(
            not torch.equal(v, weights[k]) for k, v in live.state_dict().items()):
        raise RuntimeError("a protected parameter changed")
    # Measure only after the original decision. Keep rejected candidates out of checkpoints.
    baseline = evaluate(live, cfg, domains, test)
    if baseline != history[-1]["test"]:
        raise RuntimeError("source test scores do not reproduce")
    scores = evaluate(candidate, cfg, domains, test)
    result.update(decision=reason, attempts=attempts, test_before=baseline, candidate_test=scores,
                  gates=gate_means(candidate, cfg, eid, domains, test),
                  test=scores if reason == "accepted" else baseline)
    # Fresh audit stream, independent of both the 512-sample probes and the original test.
    audit = deepcopy(cfg)
    audit.data.multidomain_eval_samples = 2048
    seed = 88244
    result["audit"] = dict(seed=seed, before=evaluate(live, audit, domains, seed),
                           candidate=evaluate(candidate, audit, domains, seed),
                           gates=gate_means(candidate, audit, eid, domains, seed))
    if reason == "accepted":
        save_moe_checkpoint(out, candidate, cfg, step=31, metrics=result)
        restored, _ = load_moe_checkpoint(out, cfg)
        if state_dict_digest(restored) != state_dict_digest(candidate) or evaluate(
                restored, cfg, domains, test) != scores:
            raise RuntimeError("checkpoint failed verification")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/learned-routing-final"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    configure_determinism(True)
    report = {}
    for arm in ("long", "backtrack"):
        for seed in range(3):
            name = f"{arm}-{seed}"
            source = args.root / arm / f"seed{seed}" / "recall-first-repeat/adaptive/last"
            row = run_one(source, args.out / name)
            report[name] = row
            print(name, row["training"]["steps"], row["decision"], row["test"], row.get("gates"),
                  flush=True)
            (args.out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

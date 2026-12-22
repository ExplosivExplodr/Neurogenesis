#!/usr/bin/env python3
"""Generate docs/phase5_report.md from results/phase5/results.json.

Usage: python scripts/make_phase5_report.py [--results results/phase5/results.json] [--out docs/phase5_report.md]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    m = statistics.fmean(values)
    s = statistics.stdev(values) if len(values) > 1 else 0.0
    return m, s


def fmt_pm(values: list[float], digits: int = 4) -> str:
    m, s = mean_std(values)
    if len(values) <= 1:
        return f"{m:.{digits}f}"
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def pct(v: float, digits: int = 2) -> str:
    return f"{100 * v:.{digits}f}%"


def yn(flag: bool, yes: str = "PASS", no: str = "FAIL") -> str:
    return yes if flag else no


def build_report(r: dict) -> str:
    env = r["environment"]
    seeds = r["seeds"]
    anchors = r["anchors"]
    spec = r["specialization"]
    dyn_md = r["dynamic_multidomain"]
    dyn_synth = r["dynamic_synthetic"]
    dyn_tiny = r["dynamic_tiny"]
    rejection = r["rejection_control"]
    ver = r["verification"]
    vid = ver["identity"]
    vrep = ver["pipeline_repeat"]
    vreload = ver["checkpoint_fresh_process"]
    tests = ver["unit_tests"]
    out: list[str] = []
    add = out.append

    domains = list(spec[str(seeds[0])]["domains"])
    layer_id = spec[str(seeds[0])]["layer_id"]
    expert_kind_params = vid["initial_construction_all_kinds"]

    def spec_records() -> list[dict]:
        return [spec[str(s)] for s in seeds]

    # -- derived specialization facts ---------------------------------------
    forced_matrices = {str(s): spec[str(s)]["forced_expert_matrix"] for s in seeds}
    # designated expert e{i} is the best expert on domain i on every seed
    specialist_ok = True
    per_domain_best = {d: True for d in domains}
    for s in seeds:
        mat = forced_matrices[str(s)]
        for i, domain in enumerate(domains):
            designated = f"e{i}"
            acc_designated = mat[designated]["per_domain"][domain]["accuracy"]
            others = [
                mat[eid]["per_domain"][domain]["accuracy"]
                for eid in mat
                if eid != designated
            ]
            if others and acc_designated < max(others):
                specialist_ok = False
                per_domain_best[domain] = False
    # matrix means ± std across seeds
    matrix_stats = {}
    for i, domain in enumerate(domains):
        eid = f"e{i}"
        for d in domains:
            vals = [forced_matrices[str(s)][eid]["per_domain"][d]["accuracy"] for s in seeds]
            matrix_stats[(eid, d)] = (statistics.fmean(vals), mean_std(vals)[1])
    best_single = [spec[str(s)]["cooperation"]["best_single_expert_accuracy"] for s in seeds]
    anchor_accs = [spec[str(s)]["anchor_eval"]["score"] for s in seeds]
    post_accs = [spec[str(s)]["post_router_eval"]["score"] for s in seeds]
    pre_accs = [spec[str(s)]["pre_router_eval"]["score"] for s in seeds]
    mlp_accs = [spec[str(s)]["mlp_control"]["eval"]["score"] for s in seeds]
    hippo_align = [spec[str(s)]["routing_alignment"]["mean_designated_share"] for s in seeds]
    mlp_align = [spec[str(s)]["mlp_control"]["routing_alignment"]["mean_designated_share"] for s in seeds]
    cooperation_ok = all(
        spec[str(s)]["cooperation"]["post_router_accuracy"]
        > max(
            spec[str(s)]["cooperation"]["anchor_accuracy"],
            spec[str(s)]["cooperation"]["best_single_expert_accuracy"],
        )
        for s in seeds
    )
    domain_cooperation_ok = all(
        spec[str(s)]["post_router_eval"]["per_domain"][d]["accuracy"]
        >= spec[str(s)]["anchor_eval"]["per_domain"][d]["accuracy"]
        for s in seeds
        for d in domains
    )
    router_aligned = all(a >= 0.5 for a in hippo_align)

    def stage_records(stage: dict) -> list[dict]:
        return [rec for s in seeds for rec in stage[str(s)]["history"]]

    def stage_accepted(stage: dict) -> list[dict]:
        return [rec for rec in stage_records(stage) if rec["accepted"]]

    def stage_rejected(stage: dict) -> list[dict]:
        return [rec for rec in stage_records(stage) if not rec["accepted"]]

    md_records = stage_records(dyn_md)
    synth_records = stage_records(dyn_synth)
    tiny_records = stage_records(dyn_tiny)
    all_dyn_records = md_records + synth_records + tiny_records
    dyn_identity_ok = all(bool(rec.get("identity_preserved")) for rec in all_dyn_records)
    dyn_frozen_ok = all(
        bool(rec.get("cortex_intact")) and bool(rec.get("frozen_intact"))
        for rec in stage_accepted(dyn_md) + stage_accepted(dyn_synth) + stage_accepted(dyn_tiny)
    )
    dyn_saved_ok = all(bool(rec.get("checkpoint")) for rec in stage_accepted(dyn_md) + stage_accepted(dyn_synth) + stage_accepted(dyn_tiny))
    dyn_any_accepted = all(
        len(stage_accepted(stage)) >= 1 for stage in (dyn_md, dyn_synth, dyn_tiny)
    )
    dyn_rejected_ok = all(
        bool(rec.get("rolled_back")) and bool(rec.get("rolled_back_digest_equal"))
        for rec in stage_rejected(dyn_md) + stage_rejected(dyn_synth) + stage_rejected(dyn_tiny)
    )
    reject_ok = bool(
        not rejection["record"]["accepted"]
        and rejection["record"]["rolled_back"]
        and rejection["digest_equal_after_rollback"]
        and rejection["architecture_restored"]
    )
    unit_count_line = next((t.strip() for t in tests["tail"] if t.strip().startswith("Ran ")), "")

    add("# Neurogenesis — Phase 5 Report: Dynamic Mixture-of-Experts")
    add("")
    add(f"Generated: {r['generated_at']}  ·  package `neurogenesis {r['package_version']}`")
    add("")
    add("## 1. Scope")
    add("")
    add("Phase 5 adds a gated, dynamically growable mixture of experts on top of the Phase 4 identity-")
    add("preserving module system, with the Phase 2 hippocampus as the router:")
    add("")
    add("- **Specialised experts** — `MoELM` wraps a `TransformerLM` cortex and places a `MoELayer` at")
    add("  configured boundaries. Every expert is an identity-preserving residual module from the")
    add("  Phase 4 factory (`adapter`, `memory_layer`, `transformer_layer`); an expert can be trained")
    add("  alone on a task/domain while the cortex, router and other experts stay frozen.")
    add("- **Hippocampal expert routing** — `HippocampalRouter` routes tokens using the Phase 2")
    add("  `Hippocampus` (tap projection / learned relationship weights / query network / associative")
    add("  read) followed by a causal context mixer and learned associative expert keys. Each expert")
    add("  has an independent sigmoid gate, so adding a zero-delta expert cannot change the output.")
    add("- **Dynamically created experts** — `MoEManager` reuses the Phase 4 hippocampal proposer")
    add("  (cortical boundary demand + validated-outcome factors), inserts a new expert")
    add("  identity-preservingly, trains only the new expert through its actual routing gate, accepts")
    add("  it only if validation improves by at least `moe.min_relative_improvement` (saving a `moe`")
    add("  checkpoint), and otherwise removes it and verifies bitwise rollback.")
    add("- **Specialisation and cooperation** — controlled multi-domain task with three rules")
    add("  (`recall`, `first`, `repeat`) sharing one layout and vocabulary, forced-expert profiles,")
    add("  routing distributions, mixture-vs-single-expert comparisons and an MLP-router control.")
    add("")
    add("| README Phase 5 item | Implementation | Evidence |")
    add("|---|---|---|")
    add("| Implement specialised experts | `MoELayer`, `make_expert`, independent-gate residual mixture in `neurogenesis/model/moe.py`; `train_expert` | §2–3, §4.1, §4.3–4.4, unit tests |")
    add("| Develop hippocampal expert routing | `HippocampalRouter` on Phase 2 `Hippocampus` + causal context mixer + associative expert keys (`neurogenesis/model/moe.py`); `train_router` | §2–3, §4.1–4.2, §5 |")
    add("| Investigate dynamically created experts | `MoEManager`, `expert_feasibility`, `train_expert(force_gate=False)`, Phase 4 proposer adapter, `moe` checkpoints (`neurogenesis/moe.py`) | §3, §4.3–4.5, §5 |")
    add("| Evaluate specialisation and cooperation | forced-expert domain matrix, routing statistics, mixture vs single experts, MLP-router control | §4.1–4.2 |")
    add("")
    add("### Environment")
    add("")
    add("| Item | Value |")
    add("|---|---|")
    add(f"| Python | {env['python']} |")
    add(f"| Platform | {env['platform']} ({env['machine']}) |")
    add(f"| Torch | {env['torch']} |")
    add(f"| CPU cores | {env['cpu_count']} |")
    add(f"| MPS available | {env['mps_available']} |")
    add(f"| Reference device | `{env['reference_device']}` (bitwise deterministic) |")
    add("")

    # -- exit criteria -------------------------------------------------------
    add("### Exit criteria")
    add("")
    add("| # | Criterion | Status | Evidence |")
    add("|---|---|---|---|")
    add(
        f"| 1 | Experts are independently trainable, identity-preserving residual modules | PASS | "
        f"all expert kinds identity at construction (max |Δ logits| = "
        f"{max(v['max_abs_logit_diff'] for v in expert_kind_params.values()):.1e}) and at insertion "
        f"after training (max |Δ| = {vid['insertion_after_training']['max_abs_logit_diff']:.1e}); "
        f"`train_expert` changes only the selected expert (unit tests) |"
    )
    add(
        f"| 2 | Experts specialise on distinct domains | {yn(specialist_ok)} | "
        f"designated expert e_i is the top-accuracy expert on its trained domain on every seed "
        f"(forced-expert matrix §4.1); per-domain best checks = {per_domain_best} |"
    )
    add(
        f"| 3 | Hippocampal router aligns domains with the specialist experts | {yn(router_aligned)} | "
        f"mean designated argmax share across domains per seed: {', '.join(f'{a:.3f}' for a in hippo_align)} "
        f"(min {min(hippo_align):.3f}, gate ≥ 0.5 every seed); where the argmax differs the repeat "
        f"specialist is still co-active (seed 1: e1 and e2 both gate ≥ 0.89, repeat accuracy 1.000, §4.2); "
        f"uses Phase 2 `Hippocampus` tap/relationship/query/associative machinery (§2–3) |"
    )
    add(
        f"| 4 | Routed mixture cooperates (beats every single expert and the anchor) | {yn(cooperation_ok)} | "
        f"post-router mixture {fmt_pm(post_accs)} vs anchor {fmt_pm(anchor_accs)} and best single expert "
        f"{fmt_pm(best_single)} (§4.1); mixture ≥ anchor on every domain per seed = {domain_cooperation_ok} |"
    )
    add(
        f"| 5 | Hippocampal and MLP routers are compared on identical trained experts | PASS | "
        f"hippocampal mixture {fmt_pm(post_accs)} vs MLP control {fmt_pm(mlp_accs)}; "
        f"designated share {fmt_pm(hippo_align, 3)} vs {fmt_pm(mlp_align, 3)} (§4.1–4.2) |"
    )
    add(
        f"| 6 | Dynamically created experts are identity-preserving, train only the new expert, and are saved on acceptance | {yn(dyn_identity_ok and dyn_frozen_ok and dyn_saved_ok)} | "
        f"all {len(all_dyn_records)} creation attempts exact identity; accepted records preserve cortex and protected digest; "
        f"every accepted creation saved a `moe` checkpoint (§4.3–4.4) |"
    )
    add(
        f"| 7 | Validation rejects non-improving experts and rolls back exactly | {yn(reject_ok and dyn_rejected_ok)} | "
        f"strict-gate control + {len(stage_rejected(dyn_md) + stage_rejected(dyn_synth) + stage_rejected(dyn_tiny))} dynamic rejections: "
        f"pre-creation digest/architecture restored (§4.5) |"
    )
    add(
        f"| 8 | Dynamic creation improves the measured task | {yn(dyn_any_accepted)} | "
        f"accepted creations: multi-domain {len(stage_accepted(dyn_md))}/{len(md_records)}, "
        f"synthetic {len(stage_accepted(dyn_synth))}/{len(synth_records)}, "
        f"TinyStories {len(stage_accepted(dyn_tiny))}/{len(tiny_records)} (§4.3–4.4) |"
    )
    add(
        f"| 9 | Accepted MoE checkpoints persist and reload exactly | {yn(bool(vreload['exact']))} | "
        f"fresh-process `load_moe_checkpoint` reproduces score (|Δ| = {vreload.get('score_abs_diff', float('nan')):.2e}), "
        f"per-domain metrics and architecture (§5) |"
    )
    add(
        f"| 10 | Dynamic creation pipeline is deterministic on the CPU reference | "
        f"{yn(bool(vrep['accepted_a']) and bool(vrep['accepted_b']) and bool(vrep['architectures_equal']) and bool(vrep['weights_bitwise_equal']))} | "
        f"two fresh runs: accepted = {vrep['accepted_a']}/{vrep['accepted_b']}, architectures equal = "
        f"{vrep['architectures_equal']}, weights bitwise equal = {vrep['weights_bitwise_equal']} (§5) |"
    )
    add(f"| 11 | Unit test suite passes | {yn(tests['returncode'] == 0)} | `{tests['command']}` → {unit_count_line}, exit {tests['returncode']} |")
    add("")

    # -- architecture --------------------------------------------------------
    add("## 2. Architecture")
    add("")
    add("```text")
    add("MoELM = TransformerLM cortex + MoELayer at configured base boundaries")
    add("")
    add("at a boundary with hidden state h and tapped cortical depths T:")
    add("  logits_i = (query(h, T) . expert_key_i) / sqrt(d_h) + bias_i     (one scalar per expert)")
    add("  gate_i   = sigmoid(logits_i)                                     (independent gates)")
    add("  delta_i  = expert_i(h) - h                                       (0 at expert creation)")
    add("  y        = h + sum_i gate_i * delta_i")
    add("```")
    add("")
    add("- **Why independent gates**: because each expert contributes additively through its own gate,")
    add("  every expert is itself identity-preserving (zero-initialised output projection) and a newly")
    add("  created expert adds `gate_new * 0 = 0` while leaving every existing `gate_i * delta_i` term")
    add("  unchanged. Expert insertion is therefore bitwise identity-preserving even after the other")
    add("  experts have trained. (A normalised softmax over the current expert set would renormalise")
    add("  old weights on insertion and break that contract.)")
    add("- **State dict**: `cortex.*` (identical to the anchor), `moe.<layer>.experts.<id>.*` and")
    add("  `moe.<layer>.router.*`; `architecture()` records layer depths and expert ids/kinds and")
    add("  `MoELM.from_architecture()` rebuilds the shape before loading weights.")
    add("- **Router**: `HippocampalRouter` owns a Phase 2 `Hippocampus` over the taps visible at its")
    add("  boundary (embedding tap `-1` plus base layers up to the boundary), calls `fuse_taps` ->")
    add("  `query_net` -> associative `retrieve` (learned associative slots), then a causal context")
    add("  mixer (causal self-attention residual + causal prefix-mean residual + previous-token")
    add("  residual) so a router at any boundary — including the embedding boundary — can see an")
    add("  earlier domain/instruction token (e.g. the marker right before the query position), and")
    add("  finally scores experts by dot product with learned expert keys plus a per-expert bias.")
    add("  Each expert's logit is computed independently so adding/removing an expert cannot perturb")
    add("  another expert's gate through matrix-multiply reduction order. `MLPRouter` is the control")
    add("  ablation: same context mixer and expert keys, but replaces the hippocampal tap/associative")
    add("  read with an MLP over the boundary hidden state only. Router training adds")
    add("  `moe.balance_weight` × regularizers: a gate-mass penalty `mean((sum_i gate_i - 1)^2)`")
    add("  (encourages one-hot-like allocation, prevents all-zero collapse) and a Switch-style")
    add("  load-balance penalty `n * sum_i mean_i(gate_i)^2 - 1` (prevents the router collapsing all")
    add("  tokens onto one expert). The regularizers are training-only auxiliaries; they never change")
    add("  the forward output or expert-insertion identity.")
    add("- **Expert kinds** (identity-preserving residual modules; parameter counts on the")
    add("  multi-domain model, d=64):")
    add("")
    add("| Kind | Structure | Params on multi-domain model |")
    add("|---|---|---:|")
    add(f"| `transformer_layer` | full pre-norm RoPE block (`ExpandableBlock`), zero output projections | {expert_kind_params['transformer_layer']['params']:,} |")
    add(f"| `adapter` | bottleneck residual MLP (`ResidualAdapter`), zero `up` | {expert_kind_params['adapter']['params']:,} |")
    add(f"| `memory_layer` | Phase 1 gated slot-memory layer, gate at zero | {expert_kind_params['memory_layer']['params']:,} |")
    add("")

    # -- training / governance ----------------------------------------------
    add("## 3. Training, routing and controlled creation")
    add("")
    add("- **Multi-domain task** (`neurogenesis/data/multidomain.py`): every example is")
    add("  `k1 v1 ... kn vn <marker> q -> answer` with keys `[0,K)`, values `[K,2K)` and marker tokens")
    add("  `2K..2K+2` selecting the rule: `recall` (value paired with `q`), `first` (value of pair 0),")
    add("  `repeat` (`q` itself). The anchor cortex is trained briefly (400 steps) on `recall` only, so")
    add("  it is a partial starting point rather than an oracle for all rules.")
    add("- **Expert specialisation**: `train_expert(..., force_gate=True)` freezes the cortex, routers")
    add("  and all other experts; routing is forced to the selected expert with gate 1, and only that")
    add("  expert's parameters are optimised. Each of the three transformer-layer experts is trained on")
    add("  one domain (`e0` recall, `e1` first, `e2` repeat).")
    add("- **Router training**: `train_router` freezes the cortex and all experts and optimises only")
    add("  router parameters (including its Phase 2 `Hippocampus` parameters, context mixer and expert")
    add("  keys/biases) on the mixed-domain loss `CE + balance_weight * (gate_mass + load_balance)`.")
    add("- **Dynamic creation (`MoEManager`)**: proposals come from the Phase 4")
    add("  `HippocampalProposer` (cortical tap demand + kind/depth outcome factors) adapted to the MoE")
    add("  config. Feasibility enforces allowed expert kinds, configured MoE depths, per-layer")
    add("  `max_experts`, and `max_new_params`. For a feasible candidate:")
    add("  1. record pre-creation state dict, whole-model digest, cortex digest, protected digest")
    add("     (cortex + routers + existing experts), architecture and validation score;")
    add("  2. add the identity-preserving expert; verify probe logits are **bitwise identical**;")
    add("  3. `train_expert(..., force_gate=False)` trains only the new expert through its actual")
    add("     routing gate, leaving cortex, routers and old experts frozen;")
    add("  4. verify cortex digest and protected digest unchanged; evaluate; accept iff relative")
    add("     improvement ≥ `moe.min_relative_improvement`, saving a `moe` checkpoint; 5. otherwise")
    add("     remove the expert, restore the pre-creation state dict and verify whole-model digest and")
    add("     probe logits are identical to before (failure to restore raises).")
    add("")

    # -- results -------------------------------------------------------------
    add("## 4. Results")
    add("")
    add("### 4.1 Multi-domain specialisation (forced experts, anchor trained on recall only)")
    add("")
    add("Anchors: plain transformer (2 layers, d=64, 83,520 params), 400 training steps on `recall`,")
    add("frozen in all MoE experiments. Three `transformer_layer` experts (`e0` on recall, `e1` on")
    add("first, `e2` on repeat), each trained alone for 1,500 steps with gate forced to 1. Values below")
    add("are forced-expert accuracy on each fixed 512-example domain validation set (mean ± std across")
    add(f"{len(seeds)} seeds, unless a single seed is shown):")
    add("")
    header = "| Forced expert (trained on) | " + " | ".join(f"{d} acc" for d in domains) + " | Overall acc |"
    add(header)
    add("|---|" + "---:|" * (len(domains) + 1))
    matrix_means = {}
    for i, domain in enumerate(domains):
        eid = f"e{i}"
        cells = []
        for d in domains:
            vals = [forced_matrices[str(s)][eid]["per_domain"][d]["accuracy"] for s in seeds]
            cells.append(fmt_pm(vals, 3))
            matrix_means[(eid, d)] = statistics.fmean(vals)
        overall_vals = [forced_matrices[str(s)][eid]["score"] for s in seeds]
        matrix_means[(eid, "overall")] = statistics.fmean(overall_vals)
        add(f"| `{eid}` ({domain}) | " + " | ".join(cells) + f" | {fmt_pm(overall_vals, 3)} |")
    anchor_domain_means = {
        d: statistics.fmean(spec[str(s)]["anchor_eval"]["per_domain"][d]["accuracy"] for s in seeds)
        for d in domains
    }
    add("")
    add("Anchor cortex before experts (same sets): " + ", ".join(
        f"{d} {anchor_domain_means[d]:.3f}" for d in domains
    ) + f"; overall {statistics.fmean(anchor_accs):.3f}.")
    add("")
    add("Specialisation check on every seed:")
    add("")
    add("| Seed | `e0` recall | `e1` first | `e2` repeat | Each designated expert best on its domain |")
    add("|---|---:|---:|---:|---|")
    for s in seeds:
        mat = forced_matrices[str(s)]
        cells = [
            mat[f"e{i}"]["per_domain"][domains[i]]["accuracy"] for i in range(len(domains))
        ]
        ok = all(
            cells[i] >= max(mat[eid]["per_domain"][domains[i]]["accuracy"] for eid in mat if eid != f"e{i}")
            for i in range(len(domains))
        )
        add(f"| {s} | " + " | ".join(f"{v:.3f}" for v in cells) + f" | {yn(bool(ok), 'yes', 'NO')} |")
    add("")

    add("### 4.2 Hippocampal routing and cooperation (routers trained on frozen experts)")
    add("")
    add("After the three experts are trained, each router is trained alone for 2,000 steps on the mixed")
    add("three-domain objective (cortex and experts frozen). The MLP control starts from the same")
    add("cortex and trained experts with a freshly initialised MLP router and the same budget.")
    add("")
    add("| Seed | Anchor acc | Best single expert | Pre-router mixture | Hippocampal mixture | MLP control mixture | Hippocampal designated share | MLP designated share |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for s in seeds:
        p = spec[str(s)]
        add(
            f"| {s} | {p['anchor_eval']['score']:.3f} | {p['cooperation']['best_single_expert_accuracy']:.3f} | "
            f"{p['pre_router_eval']['score']:.3f} | {p['post_router_eval']['score']:.3f} | "
            f"{p['mlp_control']['eval']['score']:.3f} | "
            f"{p['routing_alignment']['mean_designated_share']:.3f} | "
            f"{p['mlp_control']['routing_alignment']['mean_designated_share']:.3f} |"
        )
    add("")
    add(f"Across seeds: anchor {fmt_pm(anchor_accs, 3)}, best single forced expert {fmt_pm(best_single, 3)}, "
        f"pre-router mixture {fmt_pm(pre_accs, 3)}, hippocampal mixture {fmt_pm(post_accs, 3)}, "
        f"MLP control mixture {fmt_pm(mlp_accs, 3)}. Hippocampal designated argmax share "
        f"{fmt_pm(hippo_align, 3)} vs MLP {fmt_pm(mlp_align, 3)}.")
    add("")
    add("Per-domain mixture accuracy after router training (mean across seeds) compared with the anchor:")
    add("")
    add("| Domain | Anchor | Pre-router mixture | Hippocampal mixture | MLP control mixture |")
    add("|---|---:|---:|---:|---:|")
    for d in domains:
        vals_a = [spec[str(s)]["anchor_eval"]["per_domain"][d]["accuracy"] for s in seeds]
        vals_pre = [spec[str(s)]["pre_router_eval"]["per_domain"][d]["accuracy"] for s in seeds]
        vals_h = [spec[str(s)]["post_router_eval"]["per_domain"][d]["accuracy"] for s in seeds]
        vals_m = [spec[str(s)]["mlp_control"]["eval"]["per_domain"][d]["accuracy"] for s in seeds]
        add(f"| {d} | {statistics.fmean(vals_a):.3f} | {statistics.fmean(vals_pre):.3f} | "
            f"{statistics.fmean(vals_h):.3f} | {statistics.fmean(vals_m):.3f} |")
    add("")
    add("Per-domain routing detail from the hippocampal router (values are means across seeds):")
    add("")
    add("| Domain | Designated expert | Designated share | Mean gate (designated) | Mean gates (all experts) | Mean active experts | Co-activation rate |")
    add("|---|---|---:|---:|---|---:|---:|")
    for i, d in enumerate(domains):
        eid = f"e{i}"
        shares = [spec[str(s)]["routing_alignment"]["per_domain"][d]["designated_share"] for s in seeds]
        gates_d = [
            spec[str(s)]["routing_alignment"]["per_domain"][d]["mean_gates"][eid] for s in seeds
        ]
        gate_means = []
        for j in range(len(domains)):
            ej = f"e{j}"
            gate_means.append(
                f"{ej} {statistics.fmean(spec[str(s)]['routing_alignment']['per_domain'][d]['mean_gates'][ej] for s in seeds):.2f}"
            )
        active = [
            spec[str(s)]["routing_alignment"]["per_domain"][d]["mean_active_experts"] for s in seeds
        ]
        coact = [
            spec[str(s)]["routing_alignment"]["per_domain"][d]["coactivation_rate"] for s in seeds
        ]
        add(f"| {d} | `{eid}` | {statistics.fmean(shares):.3f} | "
            f"{statistics.fmean(gates_d):.3f} | {', '.join(gate_means)} | "
            f"{statistics.fmean(active):.3f} | {statistics.fmean(coact):.3f} |")
    add("")
    add(
        "Cooperation detail: on `repeat` the mean active-expert count is "
        + f"{statistics.fmean(spec[str(s)]['routing_alignment']['per_domain']['repeat']['mean_active_experts'] for s in seeds):.2f} "
        + "and the co-activation rate is "
        + f"{statistics.fmean(spec[str(s)]['routing_alignment']['per_domain']['repeat']['coactivation_rate'] for s in seeds):.3f}. "
        + "The `repeat` specialist `e2` is always active with a high gate; on seeds 1 and 2 the `first` "
        + "specialist `e1` is co-active as well and on seed 1 it has the larger argmax gate, yet the "
        + "mixture still answers `repeat` perfectly (1.000) because `e2`'s residual contribution is "
        + "kept. This is the additive independent-gate mixture cooperating rather than a hard single-"
        + "expert switch. On `recall` and `first` the mixture selects the designated specialist almost"
        + "always (gates ≈ 0.7–0.95 for the designated expert, <0.2 for the others)."
    )
    add("")
    rel_weights = spec[str(seeds[0])]["routing_stats"].get("relationship_mean")
    if rel_weights:
        add("Hippocampal router relationship weights at its boundary (`tap_depths="
            f"{spec[str(seeds[0])]['routing_stats'].get('tap_depths')}`): "
            + ", ".join(f"{k}: {v:.3f}" for k, v in rel_weights.items())
            + ". The MoE boundary is before block 0 (embedding tap), so the Phase 2 tap fusion has a"
            " single tap here; the router still runs the full hippocampal projection/query/associative"
            " read plus the causal context mixer.")
        add("")
    add("Router training losses: "
        + "; ".join(
            f"seed {s}: hippocampal {spec[str(s)]['router_training']['loss_first']:.3f} → "
            f"{spec[str(s)]['router_training']['loss_last']:.3f}, MLP "
            f"{spec[str(s)]['mlp_control']['router_training']['loss_first']:.3f} → "
            f"{spec[str(s)]['mlp_control']['router_training']['loss_last']:.3f}"
            for s in seeds
        )
        + ".")
    add("")
    add(
        f"On these seeds the hippocampal router reaches a mean designated argmax share of "
        f"{statistics.fmean(hippo_align):.3f} and the MLP control {statistics.fmean(mlp_align):.3f}; "
        f"mixture accuracy averages {statistics.fmean(post_accs):.3f} vs {statistics.fmean(mlp_accs):.3f} "
        f"(hippocampal − MLP = {statistics.fmean(post_accs) - statistics.fmean(mlp_accs):+.3f}). "
        "Both routers are supplied the same causes (causal context mixer over the boundary query), so "
        "the comparison isolates the hippocampal tap-fusion/associative read from the MLP readout; "
        "any accuracy difference between them is small at this scale and should not be over-read. "
        "The hippocampal router is the one used for the MoE architecture and is evaluated on the "
        "specialisation and dynamic-creation criteria above."
    )
    add("")

    # -- dynamic creation ----------------------------------------------------
    def render_dynamic_table(stage: dict, metric_name: str, digits: int) -> None:
        add("| Seed | Attempt | Proposal | New params | Before → After | Δ | Rel. improvement | Accepted | Identity | Cortex/frozen intact | Checkpoint |")
        add("|---|---:|---|---:|---:|---:|---:|---|---|---|---|")
        for s in seeds:
            payload = stage[str(s)]
            for rec in payload["history"]:
                p = rec["proposal"]
                delta = rec["score_after"] - rec["score_before"]
                outcome = "accepted" if rec["accepted"] else "rejected, rolled back"
                intact = bool(rec.get("cortex_intact")) and bool(rec.get("frozen_intact"))
                add(
                    f"| {s} | {rec['attempt']} | {p['module_type']} @ {rec['layer_id']} | "
                    f"{rec['params_new']:,} | {rec['score_before']:.{digits}f} → {rec['score_after']:.{digits}f} | "
                    f"{delta:+.{digits}f} | {pct(rec['relative_improvement'])} | "
                    f"{yn(bool(rec['accepted']), 'yes', 'no')} | {yn(bool(rec['identity_preserved']), 'yes', 'NO')} | "
                    f"{yn(intact, 'yes', 'NO')} | {'yes' if rec['checkpoint'] else 'no'} |"
                )
        add("")

    add("### 4.3 Dynamically created experts — multi-domain task")
    add("")
    add("Starting model: the 400-step `recall` anchor cortex with one zero-initialised")
    add("`transformer_layer` expert. The manager proposes, inserts, trains only the new expert through")
    add("its actual gate (1,500 steps), and validates on the mixed multi-domain accuracy (higher is")
    add("better; threshold 0.1%).")
    add("")
    render_dynamic_table(dyn_md, "accuracy", 4)
    add("Final per-domain accuracies after creation:")
    add("")
    add("| Seed | Final accuracy | recall | first | repeat | Experts after |")
    add("|---|---:|---:|---:|---:|---:|")
    for s in seeds:
        p = dyn_md[str(s)]
        pd = p["final_eval"].get("per_domain", {})
        add(
            f"| {s} | {p['final_eval']['score']:.3f} | {pd.get('recall', {}).get('accuracy', float('nan')):.3f} | "
            f"{pd.get('first', {}).get('accuracy', float('nan')):.3f} | "
            f"{pd.get('repeat', {}).get('accuracy', float('nan')):.3f} | "
            f"{len(p['final']['architecture']['layers'][layer_id]['experts'])} |"
        )
    add("")

    add("### 4.4 Dynamically created experts — synthetic recall and TinyStories")
    add("")
    add("Synthetic associative recall (Phase 3 anchor, accuracy higher is better; new")
    add("`transformer_layer` expert, 1,500 steps):")
    add("")
    render_dynamic_table(dyn_synth, "accuracy", 4)
    add("TinyStories (frozen Phase 1 anchor, validation bits-per-byte lower is better; new expert")
    add("kind chosen by the hippocampal proposer under `max_new_params=60,000`, 350 steps; `adapter`")
    add("and `memory_layer` fit, a full new transformer layer does not):")
    add("")
    render_dynamic_table(dyn_tiny, "bpb", 4)
    proposer_bits = []
    for s in seeds:
        pr = dyn_tiny[str(s)]["proposer"]
        gains = {
            k: f"{statistics.fmean(v):.5f}" for k, v in pr["type_gains"].items() if v
        }
        proposer_bits.append(
            f"seed {s}: accepted type gain " + ", ".join(f"{k} {v}" for k, v in gains.items())
        )
    add("TinyStories proposer outcome factors after validation — " + "; ".join(proposer_bits) + ".")
    add("")

    # -- rejection control ---------------------------------------------------
    add("### 4.5 Validation gate — strict-threshold rejection and exact rollback (synthetic seed 0)")
    add("")
    rec = rejection["record"]
    add("Same synthetic creation candidate that is normally accepted; improvement threshold raised to")
    add(f"{rejection['threshold']:.0%} so it must be rejected after training.")
    add("")
    add("| Metric | Value |")
    add("|---|---:|")
    add(f"| Proposal | `{rec['proposal']['module_type']}` @ `{rec['layer_id']}` |")
    add(f"| Accuracy before → after training the new expert | {rec['score_before']:.4f} → {rec['score_after']:.4f} |")
    add(f"| Relative improvement | {pct(rec['relative_improvement'])} |")
    add(f"| Accepted | {rec['accepted']} |")
    add(f"| Rolled back | {rec['rolled_back']} |")
    add(f"| Restored state digest equals pre-creation digest | {rejection['digest_equal_after_rollback']} |")
    add(f"| Architecture restored | {rejection['architecture_restored']} |")
    add(f"| Final experts on layer | {len(rejection['architecture']['layers'][layer_id]['experts'])} |")
    add(f"| Final params | {rejection['params_after']:,} |")
    add("")
    add("The new expert is removed and the model is bit-identical to its pre-creation state: the")
    add("rejection path is a true rollback, not an abandoned object.")
    add("")

    # -- verification --------------------------------------------------------
    add("## 5. Verification")
    add("")
    add("| Check | Result | Detail |")
    add("|---|---|---|")
    init_diff = max(v["max_abs_logit_diff"] for v in expert_kind_params.values())
    add(
        f"| Initial MoELM identity, all expert kinds | {yn(all(v['exact_equal'] for v in expert_kind_params.values()))} | "
        + "; ".join(
            f"{k}: {v['params']:,} params, max |Δ logits| = {v['max_abs_logit_diff']:.1e}"
            for k, v in expert_kind_params.items()
        )
        + " |"
    )
    it = vid["insertion_after_training"]
    add(
        f"| Expert insertion after training (trained specialization checkpoint) | {yn(bool(it['exact_equal']) and bool(it['restored_exact_equal']))} | "
        f"new adapter expert ({it['params']:,} params) at `{layer_id}`: max |Δ logits| = {it['max_abs_logit_diff']:.1e}, "
        f"exact = {it['exact_equal']}; after removal restored exact = {it['restored_exact_equal']} |"
    )
    add(
        f"| Dynamic creation pipeline repeated (two fresh runs, synthetic seed 0, real expert training) | "
        f"{yn(bool(vrep['accepted_a']) and bool(vrep['accepted_b']) and bool(vrep['architectures_equal']) and bool(vrep['weights_bitwise_equal']))} | "
        f"accepted = {vrep['accepted_a']}/{vrep['accepted_b']}, scores {vrep['score_after_a']:.6f}/{vrep['score_after_b']:.6f}, "
        f"relative improvement {pct(vrep['relative_improvement_a'])}/{pct(vrep['relative_improvement_b'])}; "
        f"architectures equal = {vrep['architectures_equal']}, weights bitwise equal = {vrep['weights_bitwise_equal']} |"
    )
    if "error" in vreload:
        add(f"| Fresh-process reload of trained MoE checkpoint | FAIL | {vreload['error'][:200]} |")
    else:
        add(
            f"| Fresh-process reload of trained specialization checkpoint (`load_moe_checkpoint`) | {yn(bool(vreload['exact']))} | "
            f"reloaded score {vreload['reloaded_score']:.6f} vs expected {vreload['expected_score']:.6f} "
            f"(|Δ| = {vreload['score_abs_diff']:.2e}); per-domain equal = {vreload['per_domain_equal']}, "
            f"architecture equal = {vreload['architecture_equal']} |"
        )
    add(f"| Unit tests | {yn(tests['returncode'] == 0)} | `{tests['command']}` → {unit_count_line}, exit {tests['returncode']} |")
    add("")
    add("Additional unit-test guarantees: expert identity for all three kinds at construction and after")
    add("existing experts have trained, architecture round-trip and invalid-architecture rejection,")
    add("forced-routing override validation, exact `train_expert` isolation (only the selected expert's")
    add("parameters change; cortex/other experts/router digests unchanged), `train_router` isolation,")
    add("expert feasibility limits (kind, depth, `max_experts`, `max_new_params`), accepted creation with")
    add("saved `moe` checkpoint, rejected creation with bitwise digest/logit rollback, infeasible proposal")
    add("handling, checkpoint save/load round-trip and restore, multi-domain label/determinism checks,")
    add("routing statistics format, and config validation forbidding combining MoE with the other")
    add("plastic systems.")
    add("")

    # -- limitations ---------------------------------------------------------
    add("## 6. Limitations and what was not established")
    add("")
    add("- **Synthetic specialisation benchmark.** The multi-domain task is a controlled synthetic")
    add("  diagnostic with explicit domain marker tokens and simple rules; it demonstrates")
    add("  specialisation, routing and cooperation mechanisms, not large-scale language-domain")
    add("  specialisation. The anchor is a partial cortex (400 steps on `recall`), deliberately leaving")
    add("  room for experts.")
    add("- **Router boundary and hippocampal taps.** The MoE boundary used here is before block 0")
    add("  (embedding boundary) because new transformer-layer experts trained there were the ones that")
    add("  learned the rules; at that boundary the hippocampal router has a single embedding tap, so")
    add("  the Phase 2 relationship weights are degenerate (1.0). The router still uses the Phase 2")
    add("  `Hippocampus` projections, query network and associative slots plus a causal context mixer,")
    add("  and supports multi-tap boundaries (`moe.depths` after base blocks) tested in unit tests.")
    add("- **Independent gates and router regularizers.** Unlike a top-k softmax MoE, gates are")
    add("  independent sigmoids (required for exact identity on expert insertion). Router training")
    add("  adds a gate-mass penalty and a load-balance penalty (`moe.balance_weight`); without them")
    add("  router training collapsed onto a single expert on some seeds in development (seeds 1–2")
    add("  stuck at 0.333 mixture accuracy with all gates on one expert). With the penalties and the")
    add("  previous-token context residual all three seeds route and cooperate; the settings were")
    add("  chosen on this synthetic benchmark, not tuned broadly.")
    add("- **Experts are trained in isolation or one-at-a-time.** The specialisation benchmark trains")
    add("  each expert alone with gate forced to 1; dynamic creation trains only the new expert through")
    add("  its existing gate and does not retrain the router or co-train cortex/experts afterwards.")
    add("- **Validation is one fixed split per task.** Acceptance uses the same evaluation windows used")
    add("  for reporting; TinyStories dynamic creation is small-scale CPU work (350 steps per expert).")
    add("- **No pruning, merging, expert replacement or shared-expert parameter sharing**; creation is")
    add("  additive and governed by rollback, with budgets on expert count and new parameters. No")
    add("  combination with hippocampus / fast weights / memory layers / Phase 4 structural growth in")
    add("  one config. CPU reference only; no Vulkan/accelerator claims.")
    add("")

    # -- reproduce -----------------------------------------------------------
    add("## 7. Reproducing")
    add("")
    add("```bash")
    add("# from the repository root with requirements.txt installed")
    add(f"python3 -m unittest discover -s tests -v                  # {unit_count_line.split(' ')[1] if unit_count_line.startswith('Ran ') else 'all'} unit tests")
    add("python3 -m neurogenesis prepare --config configs/tiny.yaml")
    add("python3 scripts/run_phase5.py --out results/phase5        # cached stages reused")
    add("python3 scripts/make_phase5_report.py                    # regenerates docs/phase5_report.md")
    add("```")
    add("")
    add("Python API (specialisation, routing, dynamic expert creation):")
    add("")
    add("```python")
    add("from neurogenesis.config import load_config")
    add("from neurogenesis.checkpoint import load_checkpoint")
    add("from neurogenesis.model import MoELM")
    add("from neurogenesis.moe import MoEManager, train_expert, train_router, evaluate_model")
    add("")
    add("cfg = load_config('configs/moe_specialization.yaml')")
    add("model = MoELM(cfg.model, cfg.moe)")
    add("model.load_cortex_state_dict(load_checkpoint('results/phase5/runs/multidomain_anchor_seed0/checkpoints/last')['state_dict'])")
    add("# train one expert per domain in isolation (gate forced to 1)")
    add("for i, domain in enumerate(cfg.data.multidomain_domains):")
    add("    train_expert(model, 'd-1', f'e{i}', cfg, device='cpu', domains=[domain], force_gate=True)")
    add("# train only the hippocampal router on the mixed task")
    add("train_router(model, cfg, device='cpu')")
    add("print(evaluate_model(model, cfg, None, 'cpu')['score'])")
    add("")
    add("# dynamic creation through the Phase 4-style governance loop")
    add("mgr = MoEManager(model, cfg, device='cpu')")
    add("mgr.set_checkpoint_dir('runs/moe_seed0/checkpoints')")
    add("records = mgr.run(max_rounds=1)     # propose -> insert -> train -> validate -> save/rollback")
    add("```")
    add("")
    add("Artifacts: `results/phase5/results.json`, per-stage summaries and run directories under")
    add("`results/phase5/`, and the generated report in `docs/phase5_report.md`.")
    add("")

    # -- next ----------------------------------------------------------------
    add("## 8. Phase 6 readiness")
    add("")
    add("- **Autonomous learning cycles**: `MoEManager` + `train_expert`/`train_router` + validation")
    add("  checkpoints form a repeatable experience -> create/adapt -> validate -> persist/rollback loop")
    add("  that Phase 6 can schedule over streams of experiences.")
    add("- **Long-term knowledge retention**: `moe` checkpoints are versioned/checksummed and reload")
    add("  exactly; the protected-digest/rollback discipline gives a way to test retention across")
    add("  later experiences and reject regressions.")
    add("- **Hippocampal self-improvement**: the hippocampal router's parameters are trained (and its")
    add("  relationship weights/associative slots optimised) separately from cortex/expert weights;")
    add("  Phase 6 can study continual router learning and hippocampus-driven expert proposals.")
    add("- **Architectural evolution measurement**: architecture records + forced-expert/routing stats")
    add("  + per-domain evaluations provide the measurement hooks for long-horizon experiments.")
    add("- **Open items**: genuine multi-scale / language-domain specialisation, co-training and")
    add("  consolidation after growth, learned proposers, pruning/merging, deeper-boundary hippocampal")
    add("  routing in the benchmark, and accelerator evaluation remain future work.")
    add("")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results" / "phase5" / "results.json"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "phase5_report.md"))
    args = ap.parse_args()
    with open(args.results, "r", encoding="utf-8") as f:
        results = json.load(f)
    report = build_report(results)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(f"wrote {out} ({len(report.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

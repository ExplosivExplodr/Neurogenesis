# Neurogenesis — Phase 5 Report: Dynamic Mixture-of-Experts

Generated: 2026-12-21T07:44:22+00:00  ·  package `neurogenesis 0.1.0`

## 1. Scope

Phase 5 adds a gated, dynamically growable mixture of experts on top of the Phase 4 identity-
preserving module system, with the Phase 2 hippocampus as the router:

- **Specialised experts** — `MoELM` wraps a `TransformerLM` cortex and places a `MoELayer` at
  configured boundaries. Every expert is an identity-preserving residual module from the
  Phase 4 factory (`adapter`, `memory_layer`, `transformer_layer`); an expert can be trained
  alone on a task/domain while the cortex, router and other experts stay frozen.
- **Hippocampal expert routing** — `HippocampalRouter` routes tokens using the Phase 2
  `Hippocampus` (tap projection / learned relationship weights / query network / associative
  read) followed by a causal context mixer and learned associative expert keys. Each expert
  has an independent sigmoid gate, so adding a zero-delta expert cannot change the output.
- **Dynamically created experts** — `MoEManager` reuses the Phase 4 hippocampal proposer
  (cortical boundary demand + validated-outcome factors), inserts a new expert
  identity-preservingly, trains only the new expert through its actual routing gate, accepts
  it only if validation improves by at least `moe.min_relative_improvement` (saving a `moe`
  checkpoint), and otherwise removes it and verifies bitwise rollback.
- **Specialisation and cooperation** — controlled multi-domain task with three rules
  (`recall`, `first`, `repeat`) sharing one layout and vocabulary, forced-expert profiles,
  routing distributions, mixture-vs-single-expert comparisons and an MLP-router control.

| README Phase 5 item | Implementation | Evidence |
|---|---|---|
| Implement specialised experts | `MoELayer`, `make_expert`, independent-gate residual mixture in `neurogenesis/model/moe.py`; `train_expert` | §2–3, §4.1, §4.3–4.4, unit tests |
| Develop hippocampal expert routing | `HippocampalRouter` on Phase 2 `Hippocampus` + causal context mixer + associative expert keys (`neurogenesis/model/moe.py`); `train_router` | §2–3, §4.1–4.2, §5 |
| Investigate dynamically created experts | `MoEManager`, `expert_feasibility`, `train_expert(force_gate=False)`, Phase 4 proposer adapter, `moe` checkpoints (`neurogenesis/moe.py`) | §3, §4.3–4.5, §5 |
| Evaluate specialisation and cooperation | forced-expert domain matrix, routing statistics, mixture vs single experts, MLP-router control | §4.1–4.2 |

### Environment

| Item | Value |
|---|---|
| Python | 3.15.2 |
| Platform | macOS-26.6.2-arm64-arm-64bit-Mach-O (arm64) |
| Torch | 2.15.0 |
| CPU cores | 10 |
| MPS available | True |
| Reference device | `cpu` (bitwise deterministic) |

### Exit criteria

| # | Criterion | Status | Evidence |
|---|---|---|---|
| 1 | Experts are independently trainable, identity-preserving residual modules | PASS | all expert kinds identity at construction (max |Δ logits| = 0.0e+00) and at insertion after training (max |Δ| = 0.0e+00); `train_expert` changes only the selected expert (unit tests) |
| 2 | Experts specialise on distinct domains | PASS | designated expert e_i is the top-accuracy expert on its trained domain on every seed (forced-expert matrix §4.1); per-domain best checks = {'recall': True, 'first': True, 'repeat': True} |
| 3 | Hippocampal router aligns domains with the specialist experts | PASS | mean designated argmax share across domains per seed: 1.000, 0.667, 1.000 (min 0.667, gate ≥ 0.5 every seed); where the argmax differs the repeat specialist is still co-active (seed 1: e1 and e2 both gate ≥ 0.89, repeat accuracy 1.000, §4.2); uses Phase 2 `Hippocampus` tap/relationship/query/associative machinery (§2–3) |
| 4 | Routed mixture cooperates (beats every single expert and the anchor) | PASS | post-router mixture 0.7346 ± 0.0129 vs anchor 0.2949 ± 0.0149 and best single expert 0.4642 ± 0.0000 (§4.1); mixture ≥ anchor on every domain per seed = True |
| 5 | Hippocampal and MLP routers are compared on identical trained experts | PASS | hippocampal mixture 0.7346 ± 0.0129 vs MLP control 0.7316 ± 0.0258; designated share 0.889 ± 0.192 vs 0.886 ± 0.190 (§4.1–4.2) |
| 6 | Dynamically created experts are identity-preserving, train only the new expert, and are saved on acceptance | PASS | all 9 creation attempts exact identity; accepted records preserve cortex and protected digest; every accepted creation saved a `moe` checkpoint (§4.3–4.4) |
| 7 | Validation rejects non-improving experts and rolls back exactly | PASS | strict-gate control + 0 dynamic rejections: pre-creation digest/architecture restored (§4.5) |
| 8 | Dynamic creation improves the measured task | PASS | accepted creations: multi-domain 3/3, synthetic 3/3, TinyStories 3/3 (§4.3–4.4) |
| 9 | Accepted MoE checkpoints persist and reload exactly | PASS | fresh-process `load_moe_checkpoint` reproduces score (|Δ| = 0.00e+00), per-domain metrics and architecture (§5) |
| 10 | Dynamic creation pipeline is deterministic on the CPU reference | PASS | two fresh runs: accepted = True/True, architectures equal = True, weights bitwise equal = True (§5) |
| 11 | Unit test suite passes | PASS | `python3 -m unittest discover -s tests` → Ran 161 tests in 2.154s, exit 0 |

## 2. Architecture

```text
MoELM = TransformerLM cortex + MoELayer at configured base boundaries

at a boundary with hidden state h and tapped cortical depths T:
  logits_i = (query(h, T) . expert_key_i) / sqrt(d_h) + bias_i     (one scalar per expert)
  gate_i   = sigmoid(logits_i)                                     (independent gates)
  delta_i  = expert_i(h) - h                                       (0 at expert creation)
  y        = h + sum_i gate_i * delta_i
```

- **Why independent gates**: because each expert contributes additively through its own gate,
  every expert is itself identity-preserving (zero-initialised output projection) and a newly
  created expert adds `gate_new * 0 = 0` while leaving every existing `gate_i * delta_i` term
  unchanged. Expert insertion is therefore bitwise identity-preserving even after the other
  experts have trained. (A normalised softmax over the current expert set would renormalise
  old weights on insertion and break that contract.)
- **State dict**: `cortex.*` (identical to the anchor), `moe.<layer>.experts.<id>.*` and
  `moe.<layer>.router.*`; `architecture()` records layer depths and expert ids/kinds and
  `MoELM.from_architecture()` rebuilds the shape before loading weights.
- **Router**: `HippocampalRouter` owns a Phase 2 `Hippocampus` over the taps visible at its
  boundary (embedding tap `-1` plus base layers up to the boundary), calls `fuse_taps` ->
  `query_net` -> associative `retrieve` (learned associative slots), then a causal context
  mixer (causal self-attention residual + causal prefix-mean residual + previous-token
  residual) so a router at any boundary — including the embedding boundary — can see an
  earlier domain/instruction token (e.g. the marker right before the query position), and
  finally scores experts by dot product with learned expert keys plus a per-expert bias.
  Each expert's logit is computed independently so adding/removing an expert cannot perturb
  another expert's gate through matrix-multiply reduction order. `MLPRouter` is the control
  ablation: same context mixer and expert keys, but replaces the hippocampal tap/associative
  read with an MLP over the boundary hidden state only. Router training adds
  `moe.balance_weight` × regularizers: a gate-mass penalty `mean((sum_i gate_i - 1)^2)`
  (encourages one-hot-like allocation, prevents all-zero collapse) and a Switch-style
  load-balance penalty `n * sum_i mean_i(gate_i)^2 - 1` (prevents the router collapsing all
  tokens onto one expert). The regularizers are training-only auxiliaries; they never change
  the forward output or expert-insertion identity.
- **Expert kinds** (identity-preserving residual modules; parameter counts on the
  multi-domain model, d=64):

| Kind | Structure | Params on multi-domain model |
|---|---|---:|
| `transformer_layer` | full pre-norm RoPE block (`ExpandableBlock`), zero output projections | 41,088 |
| `adapter` | bottleneck residual MLP (`ResidualAdapter`), zero `up` | 8,320 |
| `memory_layer` | Phase 1 gated slot-memory layer, gate at zero | 7,744 |

## 3. Training, routing and controlled creation

- **Multi-domain task** (`neurogenesis/data/multidomain.py`): every example is
  `k1 v1 ... kn vn <marker> q -> answer` with keys `[0,K)`, values `[K,2K)` and marker tokens
  `2K..2K+2` selecting the rule: `recall` (value paired with `q`), `first` (value of pair 0),
  `repeat` (`q` itself). The anchor cortex is trained briefly (400 steps) on `recall` only, so
  it is a partial starting point rather than an oracle for all rules.
- **Expert specialisation**: `train_expert(..., force_gate=True)` freezes the cortex, routers
  and all other experts; routing is forced to the selected expert with gate 1, and only that
  expert's parameters are optimised. Each of the three transformer-layer experts is trained on
  one domain (`e0` recall, `e1` first, `e2` repeat).
- **Router training**: `train_router` freezes the cortex and all experts and optimises only
  router parameters (including its Phase 2 `Hippocampus` parameters, context mixer and expert
  keys/biases) on the mixed-domain loss `CE + balance_weight * (gate_mass + load_balance)`.
- **Dynamic creation (`MoEManager`)**: proposals come from the Phase 4
  `HippocampalProposer` (cortical tap demand + kind/depth outcome factors) adapted to the MoE
  config. Feasibility enforces allowed expert kinds, configured MoE depths, per-layer
  `max_experts`, and `max_new_params`. For a feasible candidate:
  1. record pre-creation state dict, whole-model digest, cortex digest, protected digest
     (cortex + routers + existing experts), architecture and validation score;
  2. add the identity-preserving expert; verify probe logits are **bitwise identical**;
  3. `train_expert(..., force_gate=False)` trains only the new expert through its actual
     routing gate, leaving cortex, routers and old experts frozen;
  4. verify cortex digest and protected digest unchanged; evaluate; accept iff relative
     improvement ≥ `moe.min_relative_improvement`, saving a `moe` checkpoint; 5. otherwise
     remove the expert, restore the pre-creation state dict and verify whole-model digest and
     probe logits are identical to before (failure to restore raises).

## 4. Results

### 4.1 Multi-domain specialisation (forced experts, anchor trained on recall only)

Anchors: plain transformer (2 layers, d=64, 83,520 params), 400 training steps on `recall`,
frozen in all MoE experiments. Three `transformer_layer` experts (`e0` on recall, `e1` on
first, `e2` on repeat), each trained alone for 1,500 steps with gate forced to 1. Values below
are forced-expert accuracy on each fixed 512-example domain validation set (mean ± std across
3 seeds, unless a single seed is shown):

| Forced expert (trained on) | recall acc | first acc | repeat acc | Overall acc |
|---|---:|---:|---:|---:|
| `e0` (recall) | 0.736 ± 0.032 | 0.418 ± 0.045 | 0.000 ± 0.000 | 0.385 ± 0.022 |
| `e1` (first) | 0.393 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.464 ± 0.000 |
| `e2` (repeat) | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.333 ± 0.000 |

Anchor cortex before experts (same sets): recall 0.435, first 0.450, repeat 0.000; overall 0.295.

Specialisation check on every seed:

| Seed | `e0` recall | `e1` first | `e2` repeat | Each designated expert best on its domain |
|---|---:|---:|---:|---|
| 0 | 0.725 | 1.000 | 1.000 | yes |
| 1 | 0.771 | 1.000 | 1.000 | yes |
| 2 | 0.711 | 1.000 | 1.000 | yes |

### 4.2 Hippocampal routing and cooperation (routers trained on frozen experts)

After the three experts are trained, each router is trained alone for 2,000 steps on the mixed
three-domain objective (cortex and experts frozen). The MLP control starts from the same
cortex and trained experts with a freshly initialised MLP router and the same budget.

| Seed | Anchor acc | Best single expert | Pre-router mixture | Hippocampal mixture | MLP control mixture | Hippocampal designated share | MLP designated share |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.282 | 0.464 | 0.333 | 0.746 | 0.749 | 1.000 | 0.667 |
| 1 | 0.311 | 0.464 | 0.333 | 0.721 | 0.702 | 0.667 | 1.000 |
| 2 | 0.292 | 0.464 | 0.333 | 0.737 | 0.744 | 1.000 | 0.992 |

Across seeds: anchor 0.295 ± 0.015, best single forced expert 0.464 ± 0.000, pre-router mixture 0.333 ± 0.000, hippocampal mixture 0.735 ± 0.013, MLP control mixture 0.732 ± 0.026. Hippocampal designated argmax share 0.889 ± 0.192 vs MLP 0.886 ± 0.190.

Per-domain mixture accuracy after router training (mean across seeds) compared with the anchor:

| Domain | Anchor | Pre-router mixture | Hippocampal mixture | MLP control mixture |
|---|---:|---:|---:|---:|
| recall | 0.435 | 0.000 | 0.537 | 0.521 |
| first | 0.450 | 0.000 | 0.667 | 0.675 |
| repeat | 0.000 | 1.000 | 1.000 | 0.999 |

Per-domain routing detail from the hippocampal router (values are means across seeds):

| Domain | Designated expert | Designated share | Mean gate (designated) | Mean gates (all experts) | Mean active experts | Co-activation rate |
|---|---|---:|---:|---|---:|---:|
| recall | `e0` | 1.000 | 0.925 | e0 0.92, e1 0.01, e2 0.00 | 1.000 | 0.000 |
| first | `e1` | 1.000 | 0.794 | e0 0.12, e1 0.79, e2 0.01 | 1.000 | 0.000 |
| repeat | `e2` | 0.667 | 0.756 | e0 0.03, e1 0.63, e2 0.76 | 1.667 | 0.667 |

Cooperation detail: on `repeat` the mean active-expert count is 1.67 and the co-activation rate is 0.667. The `repeat` specialist `e2` is always active with a high gate; on seeds 1 and 2 the `first` specialist `e1` is co-active as well and on seed 1 it has the larger argmax gate, yet the mixture still answers `repeat` perfectly (1.000) because `e2`'s residual contribution is kept. This is the additive independent-gate mixture cooperating rather than a hard single-expert switch. On `recall` and `first` the mixture selects the designated specialist almostalways (gates ≈ 0.7–0.95 for the designated expert, <0.2 for the others).

Hippocampal router relationship weights at its boundary (`tap_depths=[-1]`): -1: 1.000. The MoE boundary is before block 0 (embedding tap), so the Phase 2 tap fusion has a single tap here; the router still runs the full hippocampal projection/query/associative read plus the causal context mixer.

Router training losses: seed 0: hippocampal 4.083 → 0.966, MLP 4.051 → 0.920; seed 1: hippocampal 4.373 → 1.092, MLP 4.388 → 1.050; seed 2: hippocampal 4.284 → 0.957, MLP 4.254 → 1.021.

On these seeds the hippocampal router reaches a mean designated argmax share of 0.889 and the MLP control 0.886; mixture accuracy averages 0.735 vs 0.732 (hippocampal − MLP = +0.003). Both routers are supplied the same causes (causal context mixer over the boundary query), so the comparison isolates the hippocampal tap-fusion/associative read from the MLP readout; any accuracy difference between them is small at this scale and should not be over-read. The hippocampal router is the one used for the MoE architecture and is evaluated on the specialisation and dynamic-creation criteria above.

### 4.3 Dynamically created experts — multi-domain task

Starting model: the 400-step `recall` anchor cortex with one zero-initialised
`transformer_layer` expert. The manager proposes, inserts, trains only the new expert through
its actual gate (1,500 steps), and validates on the mixed multi-domain accuracy (higher is
better; threshold 0.1%).

| Seed | Attempt | Proposal | New params | Before → After | Δ | Rel. improvement | Accepted | Identity | Cortex/frozen intact | Checkpoint |
|---|---:|---|---:|---:|---:|---:|---|---|---|---|
| 0 | 1 | transformer_layer @ d-1 | 41,088 | 0.2819 → 0.8861 | +0.6042 | 214.32% | yes | yes | yes | yes |
| 1 | 1 | transformer_layer @ d-1 | 41,088 | 0.3112 → 0.5332 | +0.2220 | 71.34% | yes | yes | yes | yes |
| 2 | 1 | transformer_layer @ d-1 | 41,088 | 0.2917 → 0.8047 | +0.5130 | 175.89% | yes | yes | yes | yes |

Final per-domain accuracies after creation:

| Seed | Final accuracy | recall | first | repeat | Experts after |
|---|---:|---:|---:|---:|---:|
| 0 | 0.886 | 0.658 | 1.000 | 1.000 | 2 |
| 1 | 0.533 | 0.467 | 1.000 | 0.133 | 2 |
| 2 | 0.805 | 0.414 | 1.000 | 1.000 | 2 |

### 4.4 Dynamically created experts — synthetic recall and TinyStories

Synthetic associative recall (Phase 3 anchor, accuracy higher is better; new
`transformer_layer` expert, 1,500 steps):

| Seed | Attempt | Proposal | New params | Before → After | Δ | Rel. improvement | Accepted | Identity | Cortex/frozen intact | Checkpoint |
|---|---:|---|---:|---:|---:|---:|---|---|---|---|
| 0 | 1 | transformer_layer @ d-1 | 41,088 | 0.4639 → 0.6084 | +0.1445 | 31.16% | yes | yes | yes | yes |
| 1 | 1 | transformer_layer @ d-1 | 41,088 | 0.4502 → 0.6406 | +0.1904 | 42.30% | yes | yes | yes | yes |
| 2 | 1 | transformer_layer @ d-1 | 41,088 | 0.4629 → 0.5176 | +0.0547 | 11.81% | yes | yes | yes | yes |

TinyStories (frozen Phase 1 anchor, validation bits-per-byte lower is better; new expert
kind chosen by the hippocampal proposer under `max_new_params=60,000`, 350 steps; `adapter`
and `memory_layer` fit, a full new transformer layer does not):

| Seed | Attempt | Proposal | New params | Before → After | Δ | Rel. improvement | Accepted | Identity | Cortex/frozen intact | Checkpoint |
|---|---:|---|---:|---:|---:|---:|---|---|---|---|
| 0 | 1 | adapter @ d-1 | 33,024 | 1.0347 → 1.0310 | -0.0038 | 0.36% | yes | yes | yes | yes |
| 1 | 1 | adapter @ d-1 | 33,024 | 1.0336 → 1.0294 | -0.0041 | 0.40% | yes | yes | yes | yes |
| 2 | 1 | adapter @ d-1 | 33,024 | 1.0328 → 1.0293 | -0.0035 | 0.34% | yes | yes | yes | yes |

TinyStories proposer outcome factors after validation — seed 0: accepted type gain adapter 0.00364; seed 1: accepted type gain adapter 0.00401; seed 2: accepted type gain adapter 0.00337.

### 4.5 Validation gate — strict-threshold rejection and exact rollback (synthetic seed 0)

Same synthetic creation candidate that is normally accepted; improvement threshold raised to
90% so it must be rejected after training.

| Metric | Value |
|---|---:|
| Proposal | `transformer_layer` @ `d-1` |
| Accuracy before → after training the new expert | 0.4639 → 0.6084 |
| Relative improvement | 31.16% |
| Accepted | False |
| Rolled back | True |
| Restored state digest equals pre-creation digest | True |
| Architecture restored | True |
| Final experts on layer | 1 |
| Final params | 142,945 |

The new expert is removed and the model is bit-identical to its pre-creation state: the
rejection path is a true rollback, not an abandoned object.

## 5. Verification

| Check | Result | Detail |
|---|---|---|
| Initial MoELM identity, all expert kinds | PASS | adapter: 8,320 params, max |Δ logits| = 0.0e+00; memory_layer: 7,744 params, max |Δ logits| = 0.0e+00; transformer_layer: 41,088 params, max |Δ logits| = 0.0e+00 |
| Expert insertion after training (trained specialization checkpoint) | PASS | new adapter expert (8,320 params) at `d-1`: max |Δ logits| = 0.0e+00, exact = True; after removal restored exact = True |
| Dynamic creation pipeline repeated (two fresh runs, synthetic seed 0, real expert training) | PASS | accepted = True/True, scores 0.608398/0.608398, relative improvement 31.16%/31.16%; architectures equal = True, weights bitwise equal = True |
| Fresh-process reload of trained specialization checkpoint (`load_moe_checkpoint`) | PASS | reloaded score 0.746094 vs expected 0.746094 (|Δ| = 0.00e+00); per-domain equal = True, architecture equal = True |
| Unit tests | PASS | `python3 -m unittest discover -s tests` → Ran 161 tests in 2.154s, exit 0 |

Additional unit-test guarantees: expert identity for all three kinds at construction and after
existing experts have trained, architecture round-trip and invalid-architecture rejection,
forced-routing override validation, exact `train_expert` isolation (only the selected expert's
parameters change; cortex/other experts/router digests unchanged), `train_router` isolation,
expert feasibility limits (kind, depth, `max_experts`, `max_new_params`), accepted creation with
saved `moe` checkpoint, rejected creation with bitwise digest/logit rollback, infeasible proposal
handling, checkpoint save/load round-trip and restore, multi-domain label/determinism checks,
routing statistics format, and config validation forbidding combining MoE with the other
plastic systems.

## 6. Limitations and what was not established

- **Synthetic specialisation benchmark.** The multi-domain task is a controlled synthetic
  diagnostic with explicit domain marker tokens and simple rules; it demonstrates
  specialisation, routing and cooperation mechanisms, not large-scale language-domain
  specialisation. The anchor is a partial cortex (400 steps on `recall`), deliberately leaving
  room for experts.
- **Router boundary and hippocampal taps.** The MoE boundary used here is before block 0
  (embedding boundary) because new transformer-layer experts trained there were the ones that
  learned the rules; at that boundary the hippocampal router has a single embedding tap, so
  the Phase 2 relationship weights are degenerate (1.0). The router still uses the Phase 2
  `Hippocampus` projections, query network and associative slots plus a causal context mixer,
  and supports multi-tap boundaries (`moe.depths` after base blocks) tested in unit tests.
- **Independent gates and router regularizers.** Unlike a top-k softmax MoE, gates are
  independent sigmoids (required for exact identity on expert insertion). Router training
  adds a gate-mass penalty and a load-balance penalty (`moe.balance_weight`); without them
  router training collapsed onto a single expert on some seeds in development (seeds 1–2
  stuck at 0.333 mixture accuracy with all gates on one expert). With the penalties and the
  previous-token context residual all three seeds route and cooperate; the settings were
  chosen on this synthetic benchmark, not tuned broadly.
- **Experts are trained in isolation or one-at-a-time.** The specialisation benchmark trains
  each expert alone with gate forced to 1; dynamic creation trains only the new expert through
  its existing gate and does not retrain the router or co-train cortex/experts afterwards.
- **Validation is one fixed split per task.** Acceptance uses the same evaluation windows used
  for reporting; TinyStories dynamic creation is small-scale CPU work (350 steps per expert).
- **No pruning, merging, expert replacement or shared-expert parameter sharing**; creation is
  additive and governed by rollback, with budgets on expert count and new parameters. No
  combination with hippocampus / fast weights / memory layers / Phase 4 structural growth in
  one config. CPU reference only; no Vulkan/accelerator claims.

## 7. Reproducing

```bash
# from the repository root with requirements.txt installed
python3 -m unittest discover -s tests -v                  # 161 unit tests
python3 -m neurogenesis prepare --config configs/tiny.yaml
python3 scripts/run_phase5.py --out results/phase5        # cached stages reused
python3 scripts/make_phase5_report.py                    # regenerates docs/phase5_report.md
```

Python API (specialisation, routing, dynamic expert creation):

```python
from neurogenesis.config import load_config
from neurogenesis.checkpoint import load_checkpoint
from neurogenesis.model import MoELM
from neurogenesis.moe import MoEManager, train_expert, train_router, evaluate_model

cfg = load_config('configs/moe_specialization.yaml')
model = MoELM(cfg.model, cfg.moe)
model.load_cortex_state_dict(load_checkpoint('results/phase5/runs/multidomain_anchor_seed0/checkpoints/last')['state_dict'])
# train one expert per domain in isolation (gate forced to 1)
for i, domain in enumerate(cfg.data.multidomain_domains):
    train_expert(model, 'd-1', f'e{i}', cfg, device='cpu', domains=[domain], force_gate=True)
# train only the hippocampal router on the mixed task
train_router(model, cfg, device='cpu')
print(evaluate_model(model, cfg, None, 'cpu')['score'])

# dynamic creation through the Phase 4-style governance loop
mgr = MoEManager(model, cfg, device='cpu')
mgr.set_checkpoint_dir('runs/moe_seed0/checkpoints')
records = mgr.run(max_rounds=1)     # propose -> insert -> train -> validate -> save/rollback
```

Artifacts: `results/phase5/results.json`, per-stage summaries and run directories under
`results/phase5/`, and the generated report in `docs/phase5_report.md`.

## 8. Phase 6 readiness

- **Autonomous learning cycles**: `MoEManager` + `train_expert`/`train_router` + validation
  checkpoints form a repeatable experience -> create/adapt -> validate -> persist/rollback loop
  that Phase 6 can schedule over streams of experiences.
- **Long-term knowledge retention**: `moe` checkpoints are versioned/checksummed and reload
  exactly; the protected-digest/rollback discipline gives a way to test retention across
  later experiences and reject regressions.
- **Hippocampal self-improvement**: the hippocampal router's parameters are trained (and its
  relationship weights/associative slots optimised) separately from cortex/expert weights;
  Phase 6 can study continual router learning and hippocampus-driven expert proposals.
- **Architectural evolution measurement**: architecture records + forced-expert/routing stats
  + per-domain evaluations provide the measurement hooks for long-horizon experiments.
- **Open items**: genuine multi-scale / language-domain specialisation, co-training and
  consolidation after growth, learned proposers, pruning/merging, deeper-boundary hippocampal
  routing in the benchmark, and accelerator evaluation remain future work.


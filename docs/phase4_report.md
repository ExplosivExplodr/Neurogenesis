# Neurogenesis — Phase 4 Report: Structural Plasticity

Generated: 2026-12-20T16:00:43+00:00  ·  package `neurogenesis 0.1.0`

## 1. Scope

Phase 4 lets the cortex grow its own *architecture* in a controlled, reversible way:

- **Expandable transformer layers** — `ExpandableLM` wraps a `TransformerLM` cortex and keeps
  created modules in a separate `extra` namespace interleaved through an explicit `stack`.
  New modules can be inserted at any base-layer boundary without renaming or touching cortex
  parameters (`cortex.*` keys stay identical to the anchor).
- **Controlled module creation** — a factory builds only identity-preserving modules from three
  kinds (`transformer_layer`, `adapter`, `memory_layer`) under hard budgets (parameter, module
  and depth caps, allowed types and depths).
- **Hippocampus-proposed changes** — `HippocampalProposer` uses the Phase 2 `Hippocampus` tap
  fusion over every base layer, cortical boundary-update magnitudes, and previously validated
  outcomes to rank candidate `(module_type, after_base_depth)` insertions.
- **Validation and rollback** — each candidate is inserted (identity checked exactly), only the
  new module is trained while the cortex and earlier modules are frozen (cortex digest checked),
  and it becomes permanent only if the validation metric improves relatively by at least
  `structural.min_relative_improvement`. Accepted growth is saved as an `expanded` checkpoint;
  rejected growth is removed and the pre-growth state is verified bitwise identical.

| README Phase 4 item | Implementation | Evidence |
|---|---|---|
| Implement expandable transformer layers | `ExpandableLM`, `ExpandableBlock`, `ResidualAdapter` (`neurogenesis/model/structural.py`) | §3, §4.1, 135 unit tests |
| Develop controlled module creation | `make_structural_module` + `proposal_feasibility` budgets/caps in `neurogenesis/structural.py` | §3, §4.2, §4.3 |
| Allow the hippocampus to propose structural changes | `HippocampalProposer` (`neurogenesis/proposer.py`) built on the Phase 2 `Hippocampus` | §3, §4.1, §4.2 |
| Implement architecture rollback and validation | `ArchitectureManager` (threshold gate, accepted `expanded` checkpoint, rollback verification, `restore`) | §3, §4.3–4.5 |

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
| 1 | Expandable transformer layers insert without changing baseline behaviour | PASS | identity check passed on every attempt; unit test for all 3 module types at all boundaries (max logit diff 0.0) |
| 2 | Cortex parameters untouched by growth and by new-module training | PASS | `cortex_intact` (digest before/after training) true for every attempt; `cortex.*` keys identical to anchor |
| 3 | Controlled module creation enforces hard budgets | PASS | `proposal_feasibility` rejects types/depths outside policy and any candidate breaching `max_new_params`, `max_extra_modules`, `max_layer_increase`; tested in `TestFeasibility`; observed in §4.1 |
| 4 | Hippocampus proposes the structural changes | PASS | `HippocampalProposer` (Phase 2 `Hippocampus` tap fusion over all base depths + boundary-update magnitude + outcome factors) produces the ranked proposals that drive every attempt (§3, §4.1–4.2) |
| 5 | Only validated improvements become permanent | PASS | accepted growth on every TinyStories seed ([2, 2, 2] rounds), final bpb 1.0337 ± 0.0010 → 1.0210 ± 0.0010 (Δ -0.0127 ± 0.0016); every accepted record has rel ≥ 0.001 (§4.1) |
| 6 | Rejected proposals are rolled back exactly | PASS | 4 TinyStories rejections + 0 synthetic rejections + strict-gate control: pre-growth digest and architecture restored identically every time (§4.1, §4.3–4.4) |
| 7 | Accepted architectures are persisted and reloadable | PASS | fresh-process `load_expanded_checkpoint` reproduces bpb (|Δ| = 0.00e+00) and architecture (§5) |
| 8 | Structural pipeline is deterministic on the CPU reference | PASS | two fresh accepted-growth runs: architectures equal = True, weights bitwise equal = True (§5) |
| 9 | Unit test suite passes | PASS | `python3 -m unittest discover -s tests` |

## 2. Architecture

```text
ExpandableLM.stack = [extra:m1, extra:m0, base:0, base:1, base:2, base:3]   (example)
  x = tok_emb(idx)
  for token in stack: base:k -> cortex.blocks[k]   extra:id -> extra[id](x)
  logits = cortex.lm_head(cortex.norm(x))
```

- **State dict**: `cortex.*` (byte-for-byte the anchor's keys) + `extra.<id>.*` for created modules.
- **Insertion semantics** `after_base_depth`: `-1` inserts before block 0; `k` inserts directly after
  base block `k` (before any earlier extras attached at the same boundary). `architecture()`
  records the exact stack; `ExpandableLM.from_architecture()` rebuilds it before loading weights.
- **Identity-preserving module kinds** (`make_structural_module`):

| Kind | Structure | Identity at insertion | Params on tiny cortex (d=128, d_ff=384) |
|---|---|---|---:|
| `transformer_layer` | full pre-norm RoPE block (`ExpandableBlock`) with zero `attn.proj` and `mlp.w_down` | returns `h` exactly | 213,248 |
| `adapter` | bottleneck residual MLP `h + up(gelu(down(h)))`, zero `up` | returns `h` exactly | 33,024 |
| `memory_layer` | Phase 1 gated slot-memory layer with gate at 0 | returns `h` exactly | 30,848 |

## 3. Proposal, validation and rollback

**Hippocampal proposer** (`HippocampalProposer`, holds a Phase 2 `Hippocampus` with one tap per
base layer): on a probe batch it runs the cortex, feeds every tap into `Hippocampus.fuse_taps`,
and computes per-boundary demand

```text
boundary_update[k] = mean ||h_k - h_{k-1}|| / ||h_{k-1}||        (h_{-1} = token embeddings)
demand(slot)       = normalize( relationship_weight[slot] * (0.25 + boundary_update[slot]) )
score(type, slot)  = demand(slot) * type_factor(type) * depth_factor(slot)
```

`type_factor` starts from `structural.type_prior` (`transformer_layer` 1.0, `adapter` 0.7,
`memory_layer` 0.5) and `type_factor` / `depth_factor` are multiplied by one plus the mean
relative gain of previously accepted outcomes for that type / boundary. Rejected `(type, depth)`
pairs are excluded. The proposer only proposes; permanence is decided by validation.

**Controlled module creation** — `proposal_feasibility` enforces: module type in
`structural.allowed_types`; `after_base_depth` in `candidate_depths` (default every boundary);
`len(extra) < max_extra_modules`; new transformer layers ≤ `max_layer_increase`; module params ≤
`max_new_params`. Infeasible candidates are skipped (never inserted or trained).

**Validation gate and rollback** (`ArchitectureManager.validate_proposal`):

1. Record the pre-growth state dict, whole-model digest, cortex digest, architecture and
   validation score.
2. Insert the module after base depth `slot`; check that probe logits are **bitwise identical**
   before/after insertion (identity contract).
3. Freeze the cortex and all previously accepted extras; train **only** the new module for
   `structural.train_steps` (AdamW, warmup + cosine schedule) with the existing config's data.
4. Check cortex digest unchanged; evaluate on the fixed validation set; compute relative
   improvement `(before - after)/before` for lower-is-better metrics (bpb) or
   `(after - before)/before` for higher-is-better metrics (accuracy).
5. **Accept** iff `relative_improvement >= structural.min_relative_improvement`; save an
   `expanded` checkpoint (checksummed, with the architecture record) and update the proposer's
   outcome factors. **Reject** otherwise: remove the module, restore the pre-growth state dict,
   and verify the restored whole-model digest and probe logits equal the pre-growth values;
   failure to restore exactly is an error.

Accepted checkpoints are reloadable with `load_expanded_checkpoint(path, cfg)`;
`ArchitectureManager.restore(path)` rolls the manager back to any saved expanded architecture.

## 4. Results

### 4.1 TinyStories — accepted growth on the frozen Phase 1 anchors

Anchor: Phase 1 tiny baseline (1,377,408 params, 400 steps, frozen). Validation: bits per byte on 64
fixed 256-token windows; lower is better. Per candidate: new module only, 350 steps, lr 3e-3.

| Seed | Anchor bpb | Final bpb | Δ bpb | Relative gain | Accepted rounds | Final architecture | Extra params |
|---|---:|---:|---:|---:|---|---|---:|
| 0 | 1.0347 | 1.0203 | -0.0145 | 1.40% | 2/4 (transformer_layer@-1; adapter@3) | `m0` (transformer_layer), `m3` (adapter) | 246,272 |
| 1 | 1.0336 | 1.0221 | -0.0115 | 1.11% | 2/2 (transformer_layer@-1; adapter@-1) | `m0` (transformer_layer), `m1` (adapter) | 246,272 |
| 2 | 1.0328 | 1.0207 | -0.0121 | 1.18% | 2/4 (transformer_layer@-1; adapter@3) | `m0` (transformer_layer), `m3` (adapter) | 246,272 |

Across seeds the anchor's val bpb 1.0337 ± 0.0010 becomes 1.0210 ± 0.0010 (Δ -0.0127 ± 0.0016, relative gain 1.23%). Cortex digests are unchanged on every attempt: all improvements come from the new modules while the base 1.38M-parameter cortex is untouched. Each seed accepted 2 growth rounds; total extra parameters per seed: 246,272, 246,272, 246,272.

Attempt-by-attempt history (every seed):

| Seed | Attempt | Proposal | New params | bpb before → after | Rel. improvement | Identity | Cortex intact | Outcome |
|---|---:|---|---:|---|---:|---|---|---|
| 0 | 1 | transformer_layer @ base depth -1 | 213,248 | 1.0347 → 1.0243 | 1.00% | yes | yes | accepted, saved |
| 0 | 2 | adapter @ base depth -1 | 33,024 | 1.0243 → 1.0234 | 0.09% | yes | yes | rejected, rolled back |
| 0 | 3 | memory_layer @ base depth -1 | 30,848 | 1.0243 → 1.0241 | 0.02% | yes | yes | rejected, rolled back |
| 0 | 4 | adapter @ base depth 3 | 33,024 | 1.0243 → 1.0203 | 0.40% | yes | yes | accepted, saved |
| 1 | 1 | transformer_layer @ base depth -1 | 213,248 | 1.0336 → 1.0234 | 0.99% | yes | yes | accepted, saved |
| 1 | 2 | adapter @ base depth -1 | 33,024 | 1.0234 → 1.0221 | 0.12% | yes | yes | accepted, saved |
| 2 | 1 | transformer_layer @ base depth -1 | 213,248 | 1.0328 → 1.0248 | 0.77% | yes | yes | accepted, saved |
| 2 | 2 | adapter @ base depth -1 | 33,024 | 1.0248 → 1.0239 | 0.09% | yes | yes | rejected, rolled back |
| 2 | 3 | memory_layer @ base depth -1 | 30,848 | 1.0248 → 1.0248 | 0.01% | yes | yes | rejected, rolled back |
| 2 | 4 | adapter @ base depth 3 | 33,024 | 1.0248 → 1.0207 | 0.41% | yes | yes | accepted, saved |

Notes on the sequence above:
- Per-seed outcome order — seed 0: transformer_layer@-1 (accepted), adapter@-1 (rejected), memory_layer@-1 (rejected), adapter@3 (accepted); seed 1: transformer_layer@-1 (accepted), adapter@-1 (accepted); seed 2: transformer_layer@-1 (accepted), adapter@-1 (rejected), memory_layer@-1 (rejected), adapter@3 (accepted).
- On every seed the first accepted growth is a `transformer_layer` at base depth −1 (the
  highest-demand boundary: boundary-update magnitude dominates demand). Once `max_layer_increase=1`
  is reached, further transformer layers are infeasible and the proposer moves to the remaining
  ranked candidates. Candidates that fail the 0.1% gate are rejected, rolled back and excluded;
  the run then moves to the next ranked candidate and stops when `max_extra_modules=2` is reached.
- The hippocampus proposer's `relationship_weights` start uniform (its Phase 2 tap-score heads are
  zero-initialised), so initial depth demand is driven by the measured cortical boundary-update
  magnitude; type and depth factors then update from validated outcomes. The proposer itself is
  not gradient-trained in Phase 4.

### 4.2 Controlled module creation — type showcase (seed 0 anchor, base depth −1)

Same anchor, same boundary, same training budget (350 steps, new module only); each candidate
starts from a fresh copy of the anchor. The proposer's type prior ranks transformer layer ahead
of adapter ahead of memory layer for the same demand.

| Module type | New params | bpb before | bpb after | Δ bpb | Rel. improvement | Accepted | Saved checkpoint |
|---|---:|---:|---:|---:|---:|---|---|
| `transformer_layer` | 213,248 | 1.0347 | 1.0246 | -0.0101 | 0.98% | yes | yes |
| `adapter` | 33,024 | 1.0347 | 1.0306 | -0.0041 | 0.40% | yes | yes |
| `memory_layer` | 30,848 | 1.0347 | 1.0337 | -0.0010 | 0.10% | no | no |

All three module kinds are identity-preserving and trainable by the same pipeline; on this anchor/boundary `transformer_layer` gives the largest relative bpb improvement. The showcase makes the trade-off visible: a full transformer layer costs 213,248 parameters and delivers 0.98%; an adapter costs 33,024 and delivers 0.40%; the Phase 1 memory layer costs 30,848 and delivers 0.10%. This is why growth is controlled: the proposer ranks candidates and the validation gate decides what becomes permanent.

### 4.3 Validation gate — strict-threshold rejection and exact rollback (seed 0)

Candidate: `transformer_layer` at base depth −1 (normally accepted); improvement threshold raised to
50% so the same candidate must be rejected after training.

| Metric | Value |
|---|---:|
| bpb before → after (after training the new layer) | 1.0347 → 1.0248 |
| Relative improvement | 0.96% |
| Accepted | False |
| Rolled back | True |
| Restored state digest equals pre-growth digest | True |
| Architecture restored | True |
| Final extra modules | 0 |
| Final params | 1,377,408 |

The new module is removed and the model is bit-identical to the pre-growth anchor: the rejection path
is a true rollback, not an abandoned object.

### 4.4 Synthetic associative recall — growth validated on a second task

Anchor: Phase 3 synthetic baseline (2 layers, 83,392 params, 3000 steps, 45.9% accuracy). Growth
budget: 1500 steps for the new module only. Higher accuracy is better.

| Seed | Final accuracy | Attempts | Accepted | Extra modules after | All rejected rollbacks verified |
|---|---:|---:|---:|---|---|
| 0 | 0.5635 | 2 | 2 | 2 | yes |
| 1 | 0.6865 | 2 | 2 | 2 | yes |
| 2 | 0.6465 | 2 | 2 | 2 | yes |

Attempt detail (all seeds):

| Seed | Attempt | Proposal | Accuracy before → after | Rel. improvement | Outcome |
|---|---:|---|---|---:|---|
| 0 | 1 | transformer_layer @ base depth -1 | 0.4639 → 0.5400 | 16.42% | accepted |
| 0 | 2 | adapter @ base depth -1 | 0.5400 → 0.5635 | 4.34% | accepted |
| 1 | 1 | transformer_layer @ base depth -1 | 0.4502 → 0.6816 | 51.41% | accepted |
| 1 | 2 | adapter @ base depth -1 | 0.6816 → 0.6865 | 0.72% | accepted |
| 2 | 1 | transformer_layer @ base depth -1 | 0.4629 → 0.6387 | 37.97% | accepted |
| 2 | 2 | adapter @ base depth -1 | 0.6387 → 0.6465 | 1.22% | accepted |

On this task 6 of 6 growth attempts passed the gate: the anchor was far below the ceiling and the first new transformer layer at base depth −1 plus a subsequent adapter produced large, consistent gains on every seed. The rejection/rollback path is exercised by §4.1 and §4.3 instead.

## 5. Verification

| Check | Result | Detail |
|---|---|---|
| Insertion identity, all types on the tiny cortex | PASS | transformer_layer: max |Δ logits| = 0.0e+00, 213,248 params; adapter: max |Δ logits| = 0.0e+00, 33,024 params; memory_layer: max |Δ logits| = 0.0e+00, 30,848 params |
| Accepted-growth pipeline repeated (two fresh runs, synthetic anchor, real candidate training, accept-path harness score = 1 + modules) | PASS | accepted = True/True, relative improvement 100.00% / 100.00%; architectures equal = True, weights bitwise equal = True; architecture `m0` (adapter) |
| Fresh-process reload of accepted TinyStories checkpoint (`load_expanded_checkpoint`) | PASS | reloaded bpb 1.024601 vs expected 1.024601 (|Δ| = 0.00e+00); architecture equal = True |
| Unit tests | PASS | `python3 -m unittest discover -s tests` → Ran 135 tests in 1.940s, exit 0 |

Additional unit-test guarantees: exact identity of all module types at every boundary, stack ordering and
invalid-architecture rejection, strict cortex loading, architecture round-trip, feasible/infeasible proposal
handling (types, depths, `max_new_params`, `max_extra_modules`, `max_layer_increase`), deterministic proposer
ranking and outcome updates, accepted-growth checkpoint save/load, rejected-growth bitwise rollback, restore
from saved expanded checkpoint, new-module-only training leaving the cortex digest unchanged, and config
validation forbidding combination with the other plastic systems.

## 6. Limitations and what was not established

- **Growth is additive and shallow.** New modules are inserted into a frozen cortex and trained alone;
  accepted modules stay frozen afterwards in Phase 4. Co-training the cortex with structural changes
  would risk forgetting and is not attempted here.
- **Validation is one benchmark, one fixed budget.** Acceptance uses the same 64 validation windows
  that are reported; there is no held-out confirmation beyond the anchor's own validation split, and
  the tasks are small-scale TinyStories diagnostics and a synthetic recall task.
- **The proposer is not gradient-trained.** Its hippocampus provides tap projections and relationship
  weights (uniform at initialisation); depth demand is dominated by measured cortical boundary updates
  and type/depth factors are updated from validation outcomes. It is an outcome-informed ranking
  policy, not a learned controller.
- **Type showcase uses one anchor and one depth**; type ordering may differ at other anchors, depths
  or scales. The improvement is a small-scale matched result (bpb ≈ 1.033 → ≈ 1.021, ≈ 1.2% relative).
- **No pruning, merging or layer replacement** — structural plasticity here is controlled insertion
  only (plus rollback and restore). Removal exists at the API level for rollback, not as a search action.
- **No combination with hippocampus / fast weights / memory layers in one model** (config rejects
  enabling more than one system); structural modules are proposed by a hippocampal proposer, not
  added alongside a full hippocampal network.
- **Single architecture family, CPU reference only**; no Vulkan/accelerator claims.

## 7. Reproducing

```bash
# from the repository root with requirements.txt installed
python3 -m unittest discover -s tests -v                  # 135 unit tests
python3 -m neurogenesis prepare --config configs/tiny.yaml
python3 scripts/run_phase4.py --out results/phase4        # cached stages reused
python3 scripts/make_phase4_report.py                    # regenerates docs/phase4_report.md
```

Python API (structural growth is driven by `ArchitectureManager`, not the `train` CLI):

```python
from neurogenesis.config import load_config
from neurogenesis.checkpoint import load_checkpoint
from neurogenesis.model import ExpandableLM
from neurogenesis.structural import ArchitectureManager, load_expanded_checkpoint

cfg = load_config('configs/structure_tiny.yaml')
model = ExpandableLM(cfg.model, cfg.structural)
model.load_cortex_state_dict(load_checkpoint('results/phase1/runs/tiny_baseline_seed0/checkpoints/last')['state_dict'])
mgr = ArchitectureManager(model, cfg, device='cpu')
mgr.set_checkpoint_dir('runs/structure_seed0/checkpoints')
records = mgr.run()                 # propose -> grow -> validate -> accept/save or reject/rollback
arch = mgr.current_architecture()   # stack + extras
grown, meta = load_expanded_checkpoint(records[-1].checkpoint, cfg)   # accepted architecture
```

Artifacts: `results/phase4/results.json`, per-stage summaries and run directories under `results/phase4/`,
and the generated report in `docs/phase4_report.md`.

## 8. Phase 5 readiness

- **Specialised experts**: the standalone `adapter` and `memory_layer` modules are already separate,
  independently trainable modules under the `extra.*` namespace — the natural starting point for
  specialised experts that can be routed rather than merely added to the stack.
- **Dynamic routing / MoE**: `ExpandableLM.stack` is an explicit ordering; Phase 5 can replace sequential
  application with a hippocampal router that selects among extra modules.
- **Architecture governance**: the anchor-digest, validation-gate and rollback/restore machinery gives
  Phase 5 a way to admit experts only when they improve a measured metric without regressing others.
- **Open items**: co-training/consolidation after growth, multi-task validation guards, learned proposer,
  pruning/merging actions, and larger-scale / accelerator evaluation remain future work.


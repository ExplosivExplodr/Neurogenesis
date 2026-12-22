# Phase 4 — Structural Plasticity: Usage and Layout

Quick reference for the Phase 4 implementation. Results and discussion live in
[`phase4_report.md`](phase4_report.md).

## Layout additions

```text
neurogenesis/model/structural.py   ExpandableLM (interleaved stack, cortex.* + extra.* state dict),
                                   ExpandableBlock, ResidualAdapter, make_structural_module,
                                   count_module_params
neurogenesis/proposer.py           HippocampalProposer (Phase 2 Hippocampus tap fusion over all
                                   base layers + boundary-update magnitude + outcome factors)
neurogenesis/structural.py         ArchitectureManager: feasibility caps, identity check,
                                   new-module-only training, validation gate, accept/save,
                                   reject/rollback, restore, expanded checkpoint load/save
neurogenesis/config.py             StructuralConfig; Config.structural
scripts/run_phase4.py              Phase 4 benchmark matrix + verification (cached)
scripts/make_phase4_report.py      builds docs/phase4_report.md
configs/structure_tiny.yaml        TinyStories anchor growth preset
configs/structure_synthetic.yaml   synthetic recall growth preset (cheap checks)
tests/test_structural.py           model, proposer, feasibility, checkpoints, manager
```

## Expandable cortex

`ExpandableLM(model_cfg, struct_cfg)` wraps a `TransformerLM` in `.cortex` and stores created
modules in `.extra` (a `ModuleDict`). Forward order is the explicit `model.stack` list of
`base:<block>` and `extra:<module_id>` tokens.

- `model.insert_module(module_id, kind, module, after_base_depth)` inserts after base block
  `after_base_depth` (`-1` = before block 0); `model.remove_module(module_id)` removes it.
- State dict keys are `cortex.*` (byte-for-byte the anchor's keys) and `extra.<id>.*`.
- `model.architecture()` → `{"stack": [...], "extras": {id: {"kind": ...}}}`;
  `ExpandableLM.from_architecture(model_cfg, struct_cfg, arch)` rebuilds the same shape for loading.
- Module kinds (`make_structural_module(kind, model_cfg, struct_cfg)`), all identity-preserving at
  insertion:
  - `transformer_layer` — `ExpandableBlock` (full block, zero `attn.proj` and `mlp.w_down`)
  - `adapter` — `ResidualAdapter` (bottleneck MLP, zero `up`); size `structural.adapter_hidden`
  - `memory_layer` — Phase 1 `MemoryLayer` (gate at 0); sizes `structural.memory_n_slots`,
    `structural.memory_d_mem`

## Proposer

`HippocampalProposer(model_cfg, struct_cfg)` owns a Phase 2 `Hippocampus` with one tap per base
layer (d_h = min(32, d_model), associative-only, episodic disabled).

```python
proposer = HippocampalProposer(cfg.model, cfg.structural)
proposal = proposer.propose(model, probe_batch)[0]   # ranked list of Proposal
```

- `profile(model, probe_idx)` returns mean hippocampal relationship weights per base depth,
  relative boundary-update magnitudes, and normalised `demand` per candidate boundary.
- `score(type, slot) = demand(slot) * type_factor(type) * depth_factor(slot)` where the factors are
  built from `structural.type_prior` and the mean positive relative gain of accepted outcomes.
- `record_outcome(proposal, relative_improvement, accepted)` updates the factors.
- The proposer only proposes. Acceptance is decided by `ArchitectureManager`.

## Controlled creation, validation, rollback

`ArchitectureManager(model, cfg, device="cpu", data=None, evaluate_fn=None, train_fn=None)`:

- `set_checkpoint_dir(path)` — where accepted `expanded` checkpoints are written.
- `rank_proposals(rejected=None)` — feasible proposals in score order.
- `validate_proposal(proposal)` — insert (identity checked bitwise) → train only the new module
  (`structural.train_steps`, cortex and earlier extras frozen, cortex digest checked) → evaluate →
  accept iff `relative_improvement >= structural.min_relative_improvement` (save `expanded`
  checkpoint + update proposer), else reject (remove module, restore pre-growth state dict,
  verify whole-model digest and probe logits equal pre-growth values). Any failure to restore
  exactly raises an error.
- `run(max_rounds=None, max_attempts=None)` — loop: propose best feasible not-yet-rejected
  candidate, validate, repeat until `max_rounds` accepted or budget/candidates exhausted.
- `restore(checkpoint_path)` — roll the manager back to any saved `expanded` architecture.
- `summary()` — architecture, extra stats, params, accepted/attempts, history, proposer stats.
- Custom tasks: pass `evaluate_fn(model) -> {"score": float, "direction": "lower"|"higher",
  "raw": ...}` and `train_fn(model, module_ids, seed_offset) -> {"steps", ...}`. The built-in
  evaluator supports `data.source` `tinystories` (bpb, lower better), `synthetic` (accuracy,
  higher better), `sessions` and `episodic` (accuracy, higher better). Built-in candidate training
  and the proposer probe support `tinystories` and `synthetic`.

Caps enforced by `proposal_feasibility` before anything is created:
`structural.allowed_types`, `structural.candidate_depths`, `structural.max_new_params`,
`structural.max_extra_modules`, `structural.max_layer_increase` (new `transformer_layer` modules).
`max_extra_modules: null`/absent is not allowed — budgets are explicit and finite.

Config constraints (`Config.validate`):
- `structural.enabled` cannot be combined with `memory.enabled`, `hippocampus.enabled` or
  `fast_weights.enabled`.
- `structural.candidate_depths` (if given) must be unique, in `[-1, model.n_layers)`.
- `structural.seq_len <= model.max_seq_len`; `structural.warmup_steps <= structural.train_steps`.
- Unknown `allowed_types` / `type_prior` keys and non-positive budgets are rejected.

## Expanded checkpoints

`save_expanded_checkpoint(path, model, cfg, step=..., metrics=..., extra=...)` writes the standard
versioned, checksummed checkpoint directory with `kind="expanded"`, `trainable="new_modules"`, and
the architecture record stored in the train-state extra.

`load_expanded_checkpoint(path, cfg=None)` validates the checkpoint, rebuilds the architecture from
the stored record (`ExpandableLM.from_architecture`), checks model/structural config consistency
when `cfg` is given, and loads weights strictly (`cortex.*` + `extra.*`).

## Commands

```bash
# unit tests (CPU, ~2s)
python3 -m unittest discover -s tests -v

# canonical growth loop (Python API): see docs/phase4_usage.md §"Expandable cortex"
python3 - <<'PY'
from pathlib import Path
from neurogenesis.config import load_config
from neurogenesis.checkpoint import load_checkpoint
from neurogenesis.model import ExpandableLM
from neurogenesis.structural import ArchitectureManager
cfg = load_config("configs/structure_tiny.yaml")
model = ExpandableLM(cfg.model, cfg.structural)
anchor = Path("results/phase1/runs/tiny_baseline_seed0/checkpoints/last")
model.load_cortex_state_dict(load_checkpoint(anchor)["state_dict"])
mgr = ArchitectureManager(model, cfg, device="cpu")
mgr.set_checkpoint_dir("runs/structure_playground")
mgr.run()
print(mgr.current_architecture())
PY

# full Phase 4 matrix + verification + report
python3 scripts/run_phase4.py --out results/phase4      # ~10 min on CPU; cached stages reused
python3 scripts/make_phase4_report.py
```

`run_phase4.py` reuses the Phase 1 TinyStories anchors from `results/phase1` when they match the
fingerprint/config (`--anchors phase1` requires them, `--anchors retrain` retrains into
`results/phase4`) and the Phase 3 synthetic anchors from `results/phase3/runs/synth_baseline_matched_seed*`.

## What is deliberately not here

- No co-training of cortex and new modules after growth, no pruning/merging/replacement search
  actions (removal exists for rollback).
- No gradient training of the proposer; no multi-task validation guard beyond the single
  configured evaluation.
- No integration of structural growth with hippocampus / fast weights / memory layers in one model.
- No structural growth CLI subcommand; growth is managed through `ArchitectureManager`.

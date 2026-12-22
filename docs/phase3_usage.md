# Phase 3 — Continual Learning: Usage and Layout

Quick reference for the Phase 3 implementation. Results and discussion live in
[`phase3_report.md`](phase3_report.md).

## Layout additions

```text
neurogenesis/model/fast_weights.py   FastWeightMemory, FastWeightLM (outer-product state,
                                     learnable decay, gated readback, depths -1 / block k)
neurogenesis/data/sessions.py        sequential paired-associate sessions (deterministic)
neurogenesis/learning_eval.py        slow-weight-only evaluation: learning gain, forgetting,
                                     retention, backward transfer
neurogenesis/consolidation.py        ContinualTrainer / consolidate_sessions: verified signals,
                                     EWC / L2-SP / replay protection
neurogenesis/config.py               FastWeightsConfig, ContinualConfig; train.mode: ... | fast;
                                     data.source: ... | sessions
neurogenesis/train.py                FastWeightLM build/train path (kind "fast_weight", fast.* ns)
neurogenesis/cli.py                  eval supports data.source="sessions"
scripts/run_phase3.py                Phase 3 benchmark matrix + verification (cached)
scripts/make_phase3_report.py        builds docs/phase3_report.md
configs/synthetic_fastweights.yaml   fast weights on associative recall (vs synthetic_baseline.yaml)
configs/tiny_fastweights.yaml        fast weights on TinyStories (vs tiny.yaml)
configs/continual.yaml               sequential session benchmark (methods via `continual.method`)
tests/test_fast_weights.py           recurrence equivalence, causality, gate/decay, checkpoints
tests/test_continual.py              session task, metrics, signal verification, consolidation
```

## Fast weights

```text
k_t = phi(W_k h_t), q_t = phi(W_q h_t), v_t = W_v h_t        phi(x) = elu(x) + 1
F_t = lambda * F_{t-1} + v_t k_t^T        # fast-weight matrix (runtime state, no gradient)
z_t = lambda * z_{t-1} + k_t              # normaliser state
r_t = F_t q_t / (z_t . q_t)
h'_t = h_t + gate * W_o(RMSNorm(r_t))     # gate per-channel, initialised to 0
```

- `FastWeightMemory.forward` is the parallel causal form; `forward_recurrent` is the explicit
  recurrence. Unit tests assert they agree (< 1e-5).
- `decay` is learnable via `decay_logit`; `decay_init` must be in (0, 1). The read is RMSNormed
  and `W_o` initialised at `1/sqrt(d_model)` so the zero gate gets a real gradient from step one.
- `init_std` (default `0.2`) sets the kernel/query/value projection initialisation. The larger
  than transformer-default std matters: with `0.02` the gated read was too weak on some seeds, so
  the fast-weight layer never escaped the zero gate there; at `0.2` all seeds learn.
- `FastWeightLM.depths`: `-1` = applied to the token embeddings before block 0, `k` = after block
  `k`. Only `fast.*` parameters are created beyond the baseline cortex; `cortex.*` keys/shapes are
  unchanged (same anchor-compatibility contract as Phase 1/2 memory layers).
- `train.mode=fast` freezes the cortex (digest-checked before/after), trains only `fast.*`, and
  requires `--init-from <baseline checkpoint>`. Checkpoint kind is `fast_weight`, `trainable` is
  `"all"` or `"fast"`.
- At insertion `gate = 0` reproduces the cortex logits exactly; gradient at insertion reaches the
  gate only, and once the gate is nonzero all fast-weight slow parameters receive gradient.
- The fast-weight matrix is ephemeral state for one sequence. There is no API for persisting it in
  Phase 3 (it is not a slow parameter and consolidation is what writes lasting knowledge).

## Slow-weight consolidation

`data.source='sessions'` is the Phase 3 task and is **not** runnable through
`python -m neurogenesis train` (that path raises a clear error); use the Python API or
`scripts/run_phase3.py`:

```python
from neurogenesis.config import load_config, apply_overrides
from neurogenesis.train import build_model
from neurogenesis.consolidation import consolidate_sessions, ContinualTrainer

cfg = apply_overrides(load_config("configs/continual.yaml"), ["continual.method=ewc"])
model = build_model(cfg)
result = consolidate_sessions(cfg, model)
result.history      # [[a0], [a0, a1], [a0, a1, a2]]
result.metrics      # learning_gain, avg_forgetting, avg_retention, backward_transfer, ...
```

- Sessions (`make_sessions`) are sampled once from `data.continual_seed`; keys are disjoint across
  sessions and sessions are identical for every method/seed.
- Methods (`continual.method`): `plain`, `ewc`, `l2sp`, `replay`, `ewc_replay`, `l2sp_replay`.
  Hyperparameters: `ewc_lambda`, `l2sp_lambda`, `fisher_decay`, `steps_per_session`, `lr`, ...
- Signal verification (`continual.verify_signals`, default true): `signals_per_session` may be passed
  to `ConsolidationTrainer.run` / `consolidate_sessions`; a candidate `(key, claimed_value)` is
  accepted only if it equals the session's known mapping. Rejected claims are never trained on.
  With all claims rejected for a session the run raises `ValueError`.
- EWC Fisher is the online diagonal empirical Fisher: the squared task-loss gradient of each step
  is averaged over the session's steps, then blended across sessions with `fisher_decay`.
- Replay mixes the current session's verified pairs with all previous sessions' verified pairs in
  every batch.
- `save_checkpoint(..., kind="consolidated", config=cfg)` saves a trained model; `python -m
  neurogenesis eval --config configs/continual.yaml --checkpoint <dir>` re-evaluates it in a fresh
  process.

## Config constraints

- At most one of `memory.enabled`, `hippocampus.enabled`, `fast_weights.enabled` may be true.
- `fast_weights.depths` entries must be `-1 <= d < model.n_layers`, unique, non-empty when enabled.
- `train.mode='fast'` requires `fast_weights.enabled=true` and (for a CLI run) `--init-from`.
- `data.source='sessions'` requires `vocab_size = continual_keys + continual_values + 1`,
  `train.seq_len = 2`, `continual_sessions * continual_pairs <= continual_keys`, and excludes
  memory/hippocampus systems.
- `continual.method` must be one of the six listed methods; `warmup_steps <= steps_per_session`.

## Commands

```bash
# unit tests (CPU, ~2s)
python3 -m unittest discover -s tests -v

# fast weights on synthetic recall
python3 -m neurogenesis train --config configs/synthetic_fastweights.yaml \
    --run-dir runs/synth_fw --set train.steps=3000 --set train.warmup_steps=150

# fast weights on TinyStories (matched full training)
python3 -m neurogenesis train --config configs/tiny_fastweights.yaml --run-dir runs/lm_fw

# fast weights on a frozen Phase 1 anchor (cortex digest-checked)
python3 -m neurogenesis train --config configs/tiny_fastweights.yaml --run-dir runs/lm_fw_frozen \
    --init-from results/phase1/runs/tiny_baseline_seed0/checkpoints/last \
    --set train.mode=fast --set train.steps=350 --set train.warmup_steps=20 \
    --set train.weight_decay=0.0 --set train.device=cpu

# evaluate a consolidated continual checkpoint in a fresh process
python3 -m neurogenesis eval --config configs/continual.yaml \
    --checkpoint results/phase3/runs/continual_ewc_seed0/checkpoints/last --set continual.method=ewc

# full Phase 3 matrix + verification + report
python3 scripts/run_phase3.py --out results/phase3      # ~10 min on CPU; cached stages reused
python3 scripts/make_phase3_report.py
```

`run_phase3.py` reuses the Phase 1 TinyStories anchors from `results/phase1` when they match the
fingerprint/config (`--anchors phase1` requires them, `--anchors retrain` retrains into
`results/phase3`, `--skip-lm-frozen` skips the slower frozen-anchor LM runs).

## What is deliberately not here

- No autonomous signal discovery: session boundaries, known mappings and query supervision are
  supplied by the benchmark task.
- No natural-text continual pre-training or memory-bounded replay.
- No combination of fast weights with hippocampus / Phase 1 memory layers in one model.
- No structural growth, expert routing or Vulkan/accelerator backend work (Phases 4–5 / later).

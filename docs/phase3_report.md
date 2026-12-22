# Neurogenesis — Phase 3 Report: Continual Learning

Generated: 2026-12-20T13:16:06+00:00  ·  package `neurogenesis 0.1.0`

## 1. Scope

Phase 3 implements the continual-learning stack on top of the Phase 1 cortex and Phase 2
hippocampus:

- **Fast weights** — a memory matrix written at runtime by outer products during the forward
  pass, with a learnable decay, read by a learned query, and fed back through a zero-initialised
  gate. No gradient descent touches this state; it exists for the sequence being processed.
- **Slow-weight consolidation** — experiences are consolidated into the model's slow parameters
  session by session, with optional catastrophic-forgetting protection (EWC, L2-SP, replay).
- **Verified learning signals** — a claimed association is only consolidated when an
  independent check confirms it against the known session mapping.
- **Learning evaluation** — slow-weight-only accuracy before/after each session, with learning
  gain, forgetting, retention and backward-transfer metrics.

| README Phase 3 item | Implementation | Evidence |
|---|---|---|
| Implement fast-weight learning | `FastWeightMemory` / `FastWeightLM` (`neurogenesis/model/fast_weights.py`): outer-product matrix state, learnable decay, gated readback | §3, §4.1–4.2 |
| Implement slow-weight consolidation | sequential session consolidation loop (`neurogenesis/consolidation.py`) with EWC / L2-SP / replay | §3, §4.3–4.5 |
| Investigate catastrophic forgetting prevention | forgetting & retention metrics before/after every session; 6 methods + dose-response sweeps | §4.3–4.5 |
| Implement learning evaluation | `neurogenesis/learning_eval.py`: slow-weight-only evaluation, learning gain, forgetting, retention, BWT | §4.3, §5 |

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
| 1 | Fast weights are written by outer products, not gradient descent | PASS | synthetic recall 100.0% ± 0.0% vs baseline 45.9% ± 0.8% at matched 3000 steps (§3.1); recurrence equivalence tested |
| 2 | Fast-weight state has a learnable decay and is identity-preserving at insertion | PASS | `test_parallel_equals_explicit_fast_weight_recurrence`, `test_zero_gate_is_exact_identity`, decay learns (§3, 109 unit tests) |
| 3 | Slow-weight consolidation improves session learning | PASS | learning gain 0.944 ± 0.024 (plain, §4.3) |
| 4 | Plain sequential consolidation forgets earlier sessions | PASS | avg forgetting 0.792, retention 0.208, final avg acc 0.472 (§4.3) |
| 5 | Forgetting prevention reduces forgetting | PASS | best protected method `ewc`: forgetting 0.000 (vs 0.792), final avg acc 1.000 (vs 0.472) (§4.3) |
| 6 | Protection is not just refusal to learn | PASS | learning gain remains positive for every protected method (§4.3) |
| 7 | Wrong learning signals are not consolidated into slow weights | PASS | 1 of 9 signals rejected; with verification the model keeps the true association, without it it learns the false claim (§5) |
| 8 | Learning evaluation reports learning, forgetting, retention from slow weights only | PASS | `neurogenesis/learning_eval.py`; checked by `tests/test_continual.py::TestLearningEvaluation` (§4.3) |
| 9 | Fixed-seed runs reproduce on the CPU reference | PASS | fast-weight run bitwise equal; plain and EWC continual runs repeat with identical histories and weights (§5) |
| 10 | Unit test suite passes | PASS | `python3 -m unittest discover -s tests` |

## 2. Architecture

### Fast weights

```text
k_t = phi(W_k h_t),  q_t = phi(W_q h_t),  v_t = W_v h_t          phi(x) = elu(x) + 1
F_t = λ F_{t-1} + v_t k_t^T        (fast-weight matrix, runtime state)
z_t = λ z_{t-1} + k_t              (normaliser state)
r_t = F_t q_t / (z_t . q_t)        (read, a decayed kernel-weighted average of past values)
h'_t = h_t + g ⊙ W_o(RMSNorm(r_t))  (g per-channel gate, initialised to 0)
```

- `forward()` evaluates the equivalent parallel causal form; `forward_recurrent()` runs the
  explicit recurrence. The unit tests check they agree within 1e-5.
- The fast-weight state is **not** a parameter and receives no gradient: the kernel/query/value
  projections, output projection, read norm, decay and gate are slow parameters; the matrix `F`
  and vector `z` are written from the input and reset for every sequence.
- `decay` is a learnable scalar `sigmoid(decay_logit)` in (0, 1). A decay near 1 remembers the
  whole past; a smaller decay keeps a shorter horizon. The initial value is 0.95 (`decay_init`).
- Read normalisation (`RMSNorm`) puts the read at O(1) scale, so the zero gate receives a
  substantive gradient from the first step instead of being stuck near zero.
- `depths` selects where layers attach: `-1` = on the token embeddings before block 0,
  `k` = after block `k`. The Phase 3 presets attach one layer at `-1`, where the recall signal
  is written before the attention blocks read it.
- Identity at insertion: `g = 0` → exact cortex logits; gradient flows to the gate at insertion,
  and once the gate is nonzero all fast-weight slow parameters receive gradient.

### Slow-weight consolidation and forgetting prevention

- **Task**: `data.source='sessions'` — sequential paired-associate sessions over disjoint key
  sets (`continual_sessions=3`, `continual_pairs=8`, 24 keys, 16 values, query marker 40). Each
  session fixes `[key, value]` associations sampled deterministically from `continual_seed`; all
  methods and seeds use the identical sessions.
- **Learning signal verification**: each session yields candidate `(key, claimed_value)`
  signals; with `continual.verify_signals=true` a signal is accepted only if the claim equals the
  session's independently known association. Rejected claims are never trained on.
- **Consolidation**: accepted pairs are fitted into slow weights for `steps_per_session` steps
  with AdamW (cosine schedule). Protection:
  - `ewc`: diagonal empirical Fisher accumulated online from the session's task-loss gradients
    and blended across sessions (`fisher_decay=0.5`), penalty `λ Σ F_i (θ_i − θ*_i)²` toward the
    parameters at the previous session end.
  - `l2sp`: penalty `λ Σ (θ_i − θ*_i)²` toward the parameters at the start of the session.
  - `replay`: batches mix the current session's verified pairs with all previous sessions'
    verified pairs.
  - `ewc_replay` / `l2sp_replay`: both mechanisms together.
- **Evaluation**: `evaluate_session` feeds `[<query>, key]` directly to the model with no
  episodic/fast content written, so accuracy reflects slow weights only. Metrics: learning =
  accuracy on a session right after consolidating it; learning gain = learning − pre-learning
  accuracy; forgetting = peak accuracy − final accuracy averaged over earlier sessions;
  retention = final / peak; backward transfer = final − accuracy right after first learning.

## 3. Results — fast weights

### 3.1 Synthetic associative recall (matched 3000 steps)

| Variant | Accuracy | Loss | Params |
|---|---:|---:|---:|
| Cortex only (no fast weights) | 45.9% ± 0.8% | 0.9422 ± 0.0018 | 83,392 (fast 0) |
| Cortex + fast-weight layer | 100.0% ± 0.0% | 0.0000 ± 0.0000 | 95,809 (fast 12,417) |

At the matched 3000-step budget the baseline reaches 45.9% ± 0.8% while the fast-weight model reaches 100.0% ± 0.0% (gain +54.1 percentage points). Per-seed fast-weight accuracy: 0: 100.0% / 1: 100.0% / 2: 100.0%. The fast-weight layer learns a non-zero gate and shortens its decay: gate |max| 0.194, decay 0.629, gate |max| 0.249, decay 0.618, gate |max| 0.216, decay 0.717. The 8-key/3-pair task is an in-context recall problem (remember pairs seen earlier in the same
sequence); the fast-weight matrix is written from the earlier tokens and read at the query position,
so the model no longer has to reconstruct the association through slow attention weights.

### 3.2 TinyStories — matched full training (400 steps)

| Seed | Anchor val bpb (baseline, 400 steps) | Fast-weight val bpb (400 steps) | Δ bpb | Gate abs max | Decay | Cortex params / fast params |
|---|---:|---:|---:|---:|---:|---|
| 0 | 1.0347 | 1.0310 | -0.0037 | 0.0506 | 0.902 | 1,377,408 / 41,217 |
| 1 | 1.0336 | 1.0119 | -0.0217 | 0.0581 | 0.902 | 1,377,408 / 41,217 |
| 2 | 1.0328 | 1.0235 | -0.0093 | 0.0528 | 0.901 | 1,377,408 / 41,217 |
| **mean ± sd** | **1.0337 ± 0.0010** | **1.0221 ± 0.0096** | **-0.0116 ± 0.0092** | | | |

Validation bpb improved on every seed at matched budget (mean Δ -0.0116 ± 0.0092; savings 1.13% in bpb terms). The fast-weight layer adds 2.91% parameters over the 1.38M cortex. At this tiny scale the effect is a modest but consistent improvement on the matched baseline (about 8× the Phase 1 memory-layer diagnostic's mean Δ of −0.0014, by comparison); it is a matched small-scale comparison, not a claim about larger models.

### 3.3 Fast weights on frozen Phase 1 anchors (`train.mode=fast`)

The cortex is frozen (digest-checked before/after); only the fast-weight slow parameters train for 350 steps.

| Seed | Anchor val bpb | After fast-weight-only training | Δ bpb | Gate abs max | Decay | Cortex intact |
|---|---:|---:|---:|---:|---:|---|
| 0 | 1.0347 | 1.0330 | -0.0017 | 0.0148 | 0.925 | yes |
| 1 | 1.0336 | 1.0313 | -0.0023 | 0.0144 | 0.923 | yes |
| 2 | 1.0328 | 1.0309 | -0.0019 | 0.0176 | 0.924 | yes |
| **mean ± sd** | **1.034 ± 0.001** | **1.032 ± 0.001** | **-0.002 ± 0.000** | | | |

Again the cortex digest is identical before and after training while the gate moves away from zero and the decay shortens, confirming that the fast-weight path learns and communicates without modifying cortical weights.

## 4. Results — slow-weight consolidation and forgetting

### 4.1 Main benchmark: 3 sessions × 8 pairs

| Method | Final accuracy per session (seed mean) | Final avg acc | Learning gain | Avg forgetting | Avg retention | Min retention | BWT |
|---|---|---:|---:|---:|---:|---:|---:|
| plain (no protection) | 0.0% ± 0.0% / 41.7% ± 31.5% / 100.0% ± 0.0% | **47.2% ± 10.5%** | 0.944 ± 0.024 | 0.792 ± 0.157 | 0.208 ± 0.157 | 0.000 ± 0.000 | -0.792 ± 0.157 |
| EWC (online Fisher, λ=10) | 100.0% ± 0.0% / 100.0% ± 0.0% / 100.0% ± 0.0% | **100.0% ± 0.0%** | 0.944 ± 0.024 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| L2-SP (λ=0.1) | 100.0% ± 0.0% / 100.0% ± 0.0% / 100.0% ± 0.0% | **100.0% ± 0.0%** | 0.972 ± 0.048 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| experience replay | 100.0% ± 0.0% / 100.0% ± 0.0% / 100.0% ± 0.0% | **100.0% ± 0.0%** | 0.958 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| EWC + replay | 100.0% ± 0.0% / 100.0% ± 0.0% / 100.0% ± 0.0% | **100.0% ± 0.0%** | 0.944 ± 0.024 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| L2-SP + replay | 100.0% ± 0.0% / 100.0% ± 0.0% / 100.0% ± 0.0% | **100.0% ± 0.0%** | 0.958 ± 0.072 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |

Per-seed histories (accuracy on sessions 0..t after consolidating through session t):

| Method | Seed | History |
|---|---|---|
| plain (no protection) | 0 | [1.00] -> [0.38, 1.00] -> [0.00, 0.12, 1.00] |
| plain (no protection) | 1 | [1.00] -> [0.25, 1.00] -> [0.00, 0.38, 1.00] |
| plain (no protection) | 2 | [1.00] -> [0.38, 1.00] -> [0.00, 0.75, 1.00] |
| EWC (online Fisher, λ=10) | 0 | [1.00] -> [1.00, 1.00] -> [1.00, 1.00, 1.00] |
| EWC (online Fisher, λ=10) | 1 | [1.00] -> [1.00, 1.00] -> [1.00, 1.00, 1.00] |
| EWC (online Fisher, λ=10) | 2 | [1.00] -> [1.00, 1.00] -> [1.00, 1.00, 1.00] |
| L2-SP (λ=0.1) | 0 | [1.00] -> [1.00, 1.00] -> [1.00, 1.00, 1.00] |
| L2-SP (λ=0.1) | 1 | [1.00] -> [1.00, 1.00] -> [1.00, 1.00, 1.00] |
| L2-SP (λ=0.1) | 2 | [1.00] -> [0.88, 1.00] -> [1.00, 1.00, 1.00] |
| experience replay | 0 | [1.00] -> [1.00, 1.00] -> [1.00, 1.00, 1.00] |
| experience replay | 1 | [1.00] -> [1.00, 1.00] -> [1.00, 1.00, 1.00] |
| experience replay | 2 | [1.00] -> [1.00, 1.00] -> [1.00, 1.00, 1.00] |
| EWC + replay | 0 | [1.00] -> [1.00, 1.00] -> [1.00, 1.00, 1.00] |
| EWC + replay | 1 | [1.00] -> [1.00, 1.00] -> [1.00, 1.00, 1.00] |
| EWC + replay | 2 | [1.00] -> [1.00, 1.00] -> [1.00, 1.00, 1.00] |
| L2-SP + replay | 0 | [1.00] -> [1.00, 1.00] -> [1.00, 1.00, 1.00] |
| L2-SP + replay | 1 | [1.00] -> [1.00, 1.00] -> [1.00, 1.00, 1.00] |
| L2-SP + replay | 2 | [1.00] -> [1.00, 1.00] -> [1.00, 1.00, 1.00] |

Plain sequential consolidation learns each session but overwrites earlier ones (avg forgetting 0.792, retention 0.208, final average accuracy 0.472). Every protected method reduces forgetting while still learning the new session: top on this benchmark: `ewc`, `l2sp`, `replay`, `ewc_replay`, `l2sp_replay` at avg forgetting 0.000 and final average accuracy 1.000, and all six methods keep a positive average learning gain.

### 4.2 Penalty strength (dose-response, 3 seeds)

Protection strengthens as λ increases; a penalty that is too strong can start to hurt learning of the
new session (see L2SP at λ=1). These sweeps use the same sessions and budget as the main benchmark.

| Method | λ | Final avg acc | Avg forgetting | Learning gain |
|---|---:|---:|---:|---:|
| EWC | 0.1 | 80.6% ± 6.4% | 0.292 ± 0.095 | 0.944 ± 0.024 |
| EWC | 1 | 87.5% ± 0.0% | 0.188 ± 0.000 | 0.944 ± 0.024 |
| EWC | 10 | 100.0% ± 0.0% | 0.000 ± 0.000 | 0.944 ± 0.024 |
| L2SP | 0.01 | 100.0% ± 0.0% | 0.000 ± 0.000 | 0.944 ± 0.048 |
| L2SP | 0.1 | 100.0% ± 0.0% | 0.000 ± 0.000 | 0.972 ± 0.048 |
| L2SP | 1 | 97.2% ± 2.4% | 0.042 ± 0.036 | 1.000 ± 0.000 |

`ewc_lambda=10` and `l2sp_lambda=0.1` are the values used in the main benchmark (chosen from these sweeps before
running the multi-seed matrix). Lower values interpolate between plain and protected behaviour.

### 4.3 Longer sequence: 4 sessions × 6 pairs

| Method | Final avg acc | Avg forgetting | Avg retention | Learning gain |
|---|---:|---:|---:|---:|
| plain (no protection) | 37.5% ± 8.3% | 0.833 ± 0.111 | 0.167 ± 0.111 | 0.972 ± 0.024 |
| EWC (online Fisher, λ=10) | 95.8% ± 4.2% | 0.056 ± 0.056 | 0.944 ± 0.056 | 0.958 ± 0.000 |
| L2-SP (λ=0.1) | 93.1% ± 6.4% | 0.093 ± 0.085 | 0.907 ± 0.085 | 0.958 ± 0.042 |
| experience replay | 100.0% ± 0.0% | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.986 ± 0.024 |
| EWC + replay | 100.0% ± 0.0% | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.944 ± 0.048 |
| L2-SP + replay | 100.0% ± 0.0% | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.944 ± 0.064 |

The ordering of methods is unchanged when a fourth session is added.

## 5. Verification

| Check | Result | Detail |
|---|---|---|
| Fast-weight run repeated (200 steps, synthetic, seed 0) | PASS | weights bitwise equal = True, max |Δw| = 0.00e+00, eval accuracy 0.4609 / 0.4609 |
| Plain and EWC continual runs repeated (seed 0) | PASS | ewc: histories equal = True, weights bitwise equal = True; plain: histories equal = True, weights bitwise equal = True |
| Signal verification (one wrong value claim injected in session 1) | PASS | received 9 signals, accepted 8, rejected 1 (key 23: true value 26, wrong claim 27) |
| With verification, model prediction for the corrupted query | PASS | predicted true value; session-1 final accuracy 1.00; wrong claim never trained |
| Without verification, model prediction for the corrupted query | CONFIRMED (learns the false claim) | predicted wrong value; verification is therefore doing work, not decoration |
| Saved continual checkpoint re-evaluated in a fresh process (`eval` CLI) | PASS | reloaded accuracies [1.0, 1.0, 1.0] vs expected [1.0, 1.0, 1.0] |
| Unit tests | PASS | `python3 -m unittest discover -s tests` → Ran 109 tests in 1.667s, exit 0 |

Additional unit-test guarantees: parallel/recurrent fast-weight equivalence, causality (no future leakage),
identity at zero gate, gradients at and after the gate opens, learnable decay, frozen-cortex digest
equality during fast-weight-only training, checkpoint round-trip with `fast.*` keys, session determinism,
metric formulas, rejection of invalid methods/configs, and reproducible continual runs.

## 6. Limitations and what was not established

- **Synthetic sessions, not natural experience.** The continual benchmark uses small paired-associate
  session tasks so that forgetting and retention are directly measurable. It is evidence that the
  consolidation mechanisms work, not a claim about continual pre-training on text.
- **Consolidation is supervised and session-structured.** Session boundaries, known mappings and
  query supervision are supplied; autonomous signal discovery is Phase 6 territory.
- **Protection methods have hyperparameters.** The EWC / L2-SP lambdas were selected from the
  dose-response sweeps; the ordering of methods depends on these choices, which the sweeps make visible.
- **Fast-weight gain on TinyStories is a small-scale matched result.** The fast-weight layer shines on
  in-context associative recall at this scale; on 400-step TinyStories the bpb improvement is modest
  (≈1% relative) and measured on 64 fixed validation windows — no claim of LM quality is made.
- **Replay uses stored verified pairs.** It is a strong baseline that keeps previous data; it is not
  a memory-bounded method, whereas EWC / L2-SP are.
- **No combination of fast weights and hippocampus in one model yet.** Phase 3 keeps the systems
  separate (`Config.validate` rejects enabling more than one of memory / hippocampus / fast weights).
- **One scale, one architecture family, CPU only.** No Vulkan or other accelerator claims.

## 7. Reproducing

```bash
# from the repository root with requirements.txt installed
python3 -m unittest discover -s tests -v                  # 109 unit tests
python3 -m neurogenesis prepare --config configs/tiny.yaml
python3 scripts/run_phase3.py --out results/phase3        # cached stages reused
python3 scripts/make_phase3_report.py                    # regenerates docs/phase3_report.md
```

Single runs:

```bash
# fast weights on synthetic recall
python3 -m neurogenesis train --config configs/synthetic_fastweights.yaml \
    --run-dir runs/synth_fw --set train.steps=3000 --set train.warmup_steps=150 --set train.device=cpu
# fast weights on TinyStories (matched training, or frozen-anchor mode)
python3 -m neurogenesis train --config configs/tiny_fastweights.yaml --run-dir runs/lm_fw
python3 -m neurogenesis train --config configs/tiny_fastweights.yaml --run-dir runs/lm_fw_frozen \
    --init-from results/phase1/runs/tiny_baseline_seed0/checkpoints/last \
    --set train.mode=fast --set train.steps=350 --set train.warmup_steps=20 \
    --set train.weight_decay=0.0 --set train.device=cpu
```

Continual consolidation is driven through Python (the session loop is not a `train` mode):

```python
from neurogenesis.config import load_config, apply_overrides
from neurogenesis.train import build_model
from neurogenesis.consolidation import consolidate_sessions

cfg = apply_overrides(load_config('configs/continual.yaml'), ['continual.method=ewc'])
result = consolidate_sessions(cfg, build_model(cfg))
print(result.history, result.metrics)
```

Artifacts: `results/phase3/results.json`, per-stage summaries and run directories under `results/phase3/`,
and the generated report in `docs/phase3_report.md`.

## 8. Phase 4 readiness

- **Structural plasticity interfaces**: consolidation and the fast-weight layer both live in a
  separate parameter namespace with their own checkpoint kind, so new modules or layers can be added
  without renaming cortex weights; the anchor-checkpoint + digest pattern gives the validation and
  rollback baseline Phase 4 needs.
- **Learning evaluation** is the measurement harness Phase 4 requires before any structural change
  can be accepted: any proposed growth must improve a reported metric without degrading earlier ones.
- **Open items**: autonomous signal discovery, natural-text continual learning, memory-bounded replay,
  combining fast weights with the hippocampus, and an accelerator/Vulkan backend remain future work.


# Neurogenesis — Phase 2 Report: The Hippocampus

Generated: 2026-12-18T11:41:10+00:00  ·  package `neurogenesis 0.1.0`

## 1. Scope

Phase 2 adds a separate hippocampal network that cooperates with the Phase 1 cortex: it reads
cortical representations, forms associative representations, stores and retrieves experiences,
learns which cortical depths to rely on, and communicates back to the cortex through an
identity-preserving feedback gate. Hippocampal weights are persisted in the same versioned,
checksummed checkpoint format as the cortex.

| README Phase 2 item | Implementation | Evidence |
|---|---|---|
| Develop the separate hippocampal network | `Hippocampus` / `HippocampalLM` in `neurogenesis/model/hippocampus.py`, own `hippocampus.*` parameters, checkpoint kind `hippocampal` | §3, §5, 74 unit tests |
| Implement associative representations | learned key/query/value encoders, layer-relationship fusion, learned associative slots, episodic key→value codes | §3, §4.4 |
| Implement experience retrieval | per-stream episodic store written from experience sequences and read by soft cosine attention | §4.1–4.3, §5 |
| Establish communication between cortex and hippocampus | forward taps after chosen cortex blocks → hippocampus; feedback residual through zero-initialised gate | §3, §4.4, §5 |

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
| 1 | Hippocampus is a separate network with its own parameters and checkpoints | PASS | `hippocampus.*` namespace, checkpoint kind `hippocampal` (§3, §5) |
| 2 | Associative representations are formed from cortex representations | PASS | learned key/query/value encoders + relationship-weighted tap fusion + associative slots + episodic codes (§3) |
| 3 | Experiences are retrievable across separate experiences | PASS | episodic recall 93.5% ± 11.2% vs baseline 5.6% ± 0.1% and no-episodic ablation 5.6% ± 0.1% (§4.1) |
| 4 | Communication is identity-preserving at insertion | PASS | `test_zero_gate_communication_is_exactly_identity`: max abs logit diff = 0.0 on both paths |
| 5 | Communication is learned (gate leaves zero, feedback matters) | PASS | gate abs max > 0 for every episodic and LM run (§4.1, §4.4) |
| 6 | Frozen-cortex runs leave cortex weights unchanged | PASS | cortex digest checked before/after every LM hippocampal run (`cortex_intact`) |
| 7 | Repeat run is bitwise identical on CPU | PASS | 300-step hippocampal episodic run repeated, weights and metrics equal (§5) |
| 8 | Interrupted + resumed run equals uninterrupted run | PASS | 120 + 180 steps vs 300 uninterrupted, bitwise equal (§5) |
| 9 | Written experiences survive persistence and tampering is detected | PASS | episodic state save → load reproduces logits exactly; corrupted state rejected (§5) |
| 10 | Unit test suite passes | PASS | `python3 -m unittest discover -s tests` |

## 2. Architecture

```text
experience [key, value] ──► cortex taps h_l (blocks l ∈ tap_depths)
                                  │  P_l, score s_l, α = softmax_l s_l(P_l h_l)
                                  ▼
                        fused code z_t = Σ_l α_{t,l} P_l h_{t,l}
                         │        │          │
                  key_net(z_0) value_net(z_1) query_net(z_last)
                         │        │          │
                         ▼        ▼          ▼
                    episodic store (per-stream, append-only, capacity n_slots)
                                  │  cosine attention read
                                  ▼
        learned associative slots ──► read = W_a a + W_e e
                                  │
                                  ▼
        cortex: h' = h + g ⊙ W_out(read)      (g initialised to 0)
```

- **Taps**: `TransformerLM.encode(idx, tap_depths)` returns the hidden state after each chosen
  block (0-based) without changing the forward pass. No cortex weights are read from or written to
  the hippocampus side path except through the taps and the feedback residual.
- **Layer relationship learning**: each tapped depth has its own projection `P_l` and a scalar
  score head `s_l`, zero-initialised so the initial relationship weights are uniform
  (`1 / n_taps`). Per token, `α = softmax_l s_l(P_l h_l)` and `z = Σ_l α_l P_l h_l`; the mean
  weights are reported as the learned layer relationships.
- **Associative representations**: the hippocampus holds (a) `n_assoc` learned associative slots
  read by cosine attention (used by the per-token language-model path) and (b) an episodic store
  of runtime-written key/value codes per stream.
- **Experience retrieval**: `sample_episodic_streams` delivers S separate `[key, value]`
  experiences per stream. The hippocampus encodes them into per-stream key/value codes and
  appends them to the episodic store (append-only, out-of-place tensor updates, capacity
  `n_slots`). Query sequences `[<query>, key]` retrieve by cosine attention over the stored keys.
  Retrieval supports any number of queries per stream and builds a differentiable graph back to
  the encoders within a training step.
- **Communication**: the retrieved code is projected to the cortex hidden size and added through
  a per-channel gate `g` initialised to zero. At insertion `g = 0` reproduces the cortex logits
  exactly; gradient at insertion flows to the gate but not yet to the memory module
  (`dL/dM = g · dL/dh' = 0`), the same identity-preserving pattern as the Phase 1 memory layers.
- **Persistence**: parameters are saved with the existing versioned checkpoint format
  (kind `hippocampal`, keys `cortex.*` and `hippocampus.*`). Episodic state lives outside
  parameters and can be saved/loaded separately as a checksummed directory
  (`neurogenesis/episodic_state.py`).

## 3. Tasks and presets

### Episodic paired-associate recall (`configs/episodic_*.yaml`)

- Vocabulary: 16 key tokens `[0, 16)`, 16 value tokens `[16, 32)`, one query marker `32`.
- A *stream* has `S = 4` experiences `[k_i, v_i]` (length 2, separate cortex passes), each
  storing a distinct key with a random value, followed by `S` queries `[32, k_q]` in random
  order; the target is the value paired with `k_q` in that stream.
- Associations are freshly random for every stream during training and evaluation, so no
  association can be memorised in parameters; the only way to answer is to retrieve the
  experience written earlier in the same stream. Chance accuracy is 1/16 = 6.25%.
- Cortex: 2 layers, d_model 64, 4 heads, 84,352 parameters. Hippocampus (`episodic_hippocampus.yaml`): taps at depths [0, 1], d_h 64, n_slots 16, n_assoc 16, 47,744 parameters. Training: 3000 steps × 64 streams × (4 experiences + 4 queries), joint cortex + hippocampus optimisation, AdamW lr 3e-3, 150-step warmup, cosine decay to 5%.
- Ablations: `no_episodic` (`hippocampus.use_episodic=false`: learned associative slots only, no
  experience writes) and `no_associative` (`hippocampus.use_associative=false`: episodic store only).

### Language-model diagnostic (`configs/tiny_hippocampus.yaml`)

- Phase 1 TinyStories anchors (tiny cortex, 400 baseline steps) + a hippocampus with taps at depths [0, 1, 3], d_h 64, n_assoc 32, episodic store enabled but unused in the per-token LM path. `train.mode=hippocampus` freezes the cortex (digest-checked) and trains only the 70,464 hippocampal parameters for 350 steps on TinyStories.

## 4. Results

### 4.1 Episodic paired-associate recall

| Variant | Parameters (cortex / hippocampus) | Accuracy | Loss | Wall time (s) |
|---|---|---:|---:|---:|
| Cortex only (no hippocampus) | 84,352 / 0 | 5.6% ± 0.1% | 2.7727 ± 0.0002 | 8.8 ± 0.3 |
| Cortex + hippocampus (full) | 84,352 / 47,744 | 93.5% ± 11.2% | 0.1959 ± 0.3390 | 21.4 ± 0.2 |
| Ablation: hippocampus without episodic store | 84,352 / 43,648 | 5.6% ± 0.1% | 2.7727 ± 0.0002 | 11.1 ± 0.1 |
| Ablation: hippocampus without learned associative slots | 84,352 / 41,600 | 100.0% ± 0.0% | 0.0000 ± 0.0000 | 20.8 ± 0.2 |

With freshly drawn associations every step, the cortex-only baseline stays at chance (5.6% ± 0.1%; chance 6.25%). The full hippocampus reaches 93.5% ± 11.2% (seed 0: 100.0% / seed 1: 100.0% / seed 2: 80.6%; gain +87.9 percentage points). Removing the episodic store returns the model to chance (5.6% ± 0.1%): the gain requires writing and retrieving experiences, not just having a feedback pathway or learned associative slots. Removing the learned associative slots leaves retrieval intact (100.0% ± 0.0%), so the episodic path alone is sufficient for this task.

Per-seed spread matters: some seeds learn partial retrieval within the fixed budget (see the learning curve in §4.2); no seed was trained longer or tuned per seed.

### 4.2 Learning curve of the hippocampal model

| Step | Accuracy (mean over seeds) |
|---:|---:|
| 500 | 19.7% ± 11.4% |
| 1000 | 45.3% ± 47.5% |
| 1500 | 68.6% ± 42.6% |
| 2000 | 73.8% ± 42.6% |
| 2500 | 87.5% ± 21.5% |
| 3000 | 93.5% ± 11.2% |

The hippocampus starts near chance and climbs towards high recall within the fixed 3000-step budget; the per-seed spread reflects optimisation variability at this small scale, and one seed is still improving when the budget ends (the run does not extend training for individual seeds).

### 4.3 Generalization with more experiences and shuffled-memory control

Trained with 4 experiences per stream and a capacity of 16; evaluated with streams of different sizes
(256 streams per size, same held-out sample across models).

| Experiences per stream | Accuracy (mean ± sd over seeds) |
|---:|---:|
| 1 | 97.8% ± 3.8% |
| 2 | 96.1% ± 6.8% |
| 4 | 93.8% ± 10.8% |
| 8 | 89.2% ± 18.7% |
| 16 | 83.6% ± 28.4% |

**Shuffled-memory control (4 experiences):** clean accuracy 93.8% ± 10.8% vs 6.7% ± 1.4% when stored values are rotated within each stream (every association wrong, all inputs and encoders unchanged). The drop confirms that answers come from the content actually retrieved, not from a shortcut cue in the inputs or a learned output bias.

### 4.4 Relationship weights, gates, and the language-model diagnostic

Episodic runs (mean over the last evaluation batch):

| Seed | Gate abs max | Relationship weight depth 0 | depth 1 |
|---|---:|---:|---:|
| 0 | 0.3334 | 0.0000 | 1.0000 |
| 1 | 0.1802 | 0.0000 | 1.0000 |
| 2 | 0.1475 | 0.0000 | 1.0000 |

On the episodic task the relationship learner saturates onto the last tapped block (depth 1, the final hidden state), weight 1.000 for every seed: with two taps the deepest state already carries the richest token representation for this task. The gate leaves zero in every run, so the feedback path is learned rather than inert.

Language-model diagnostic on frozen TinyStories anchors (`train.mode=hippocampus`):

| Seed | Anchor val bpb | Hippocampus val bpb | Δ bpb | Gate abs max | Relationship weights (depth 0 / 1 / 3) | Cortex intact |
|---|---:|---:|---:|---:|---|---|
| 0 | 1.0347 | 1.0337 | -0.0010 | 0.1088 | 0.311 / 0.304 / 0.385 | yes |
| 1 | 1.0336 | 1.0323 | -0.0013 | 0.1103 | 0.338 / 0.219 / 0.443 | yes |
| 2 | 1.0328 | 1.0319 | -0.0009 | 0.1159 | 0.296 / 0.333 / 0.371 | yes |
| **mean ± sd** | **1.0337 ± 0.0010** | **1.0326 ± 0.0009** | **-0.0011 ± 0.0002** | | | |

The hippocampal network trains through the taps/feedback bridge while the cortex anchor stays frozen and bit-identical. Validation bpb improved on every seed (mean Δ -0.0011 ± 0.0002). The effect is small and measured on the same 64 fixed validation windows after 350 hippocampus-only steps at tiny scale; it is a diagnostic that cortex↔hippocampus communication learns, **not** a claim of general language-model improvement. Unlike the episodic task, the LM path spreads its relationship weights across all three tapped depths, showing that the learned layer relationship is task-dependent.

## 5. Verification

| Check | Result | Detail |
|---|---|---|
| Hippocampal episodic repeat, seed 0 (300 steps twice) | PASS | weights bitwise equal = True, metrics equal = True, max |Δw| = 0.00e+00 |
| Interrupted at step 120, resumed to 300 | PASS | weights bitwise equal = True, metrics equal = True, max |Δw| = 0.00e+00 |
| Episodic state save → load into a fresh model instance | PASS | max |Δ logits| = 0.00e+00 over 8 streams × 4 experiences; an unloaded instance differs (max |Δ| = 5.24e+01) |
| Corrupted episodic state rejected | PASS | checksum check; episodic state failed checksum validation |
| Unit tests | PASS | `python3 -m unittest discover -s tests` → Ran 74 tests in 0.790s, exit 0 |

Additional unit-level guarantees: zero-gate insertion identity on both LM and episodic paths (exact
logits), gradient flow to the gate at insertion and to all hippocampal parameters after the gate
is nonzero, frozen-cortex digest equality during hippocampal training, episodic capacity and batch
validation, checkpoint round-trip with `hippocampus.*` keys, and resume rejection when hippocampal
configuration changes. Parameter checkpoint integrity (sha256, format version, key/shape checks)
is inherited from Phase 1.

## 6. Limitations and what was not established

- **No consolidation.** Experiences live in the hippocampal episodic buffer and are retrieved at
  query time; nothing is written back into cortical weights. Moving useful experiences from the
  hippocampus into the cortex (fast/slow weights) is Phase 3.
- **Task supervision, not autonomy.** The episodic task trains the joint system end-to-end with
  supervised queries; it demonstrates the retrieval mechanism, not autonomous experience gathering.
- **Cortex joint-trained on the episodic task.** The episodic comparison trains cortex + hippocampus
  jointly (same budget as the baseline). The frozen-cortex setting is exercised by the LM diagnostic
  and by the `train.mode=hippocampus` path, not across every episodic variant.
- **Layer relationship collapses on the episodic task.** On two tapped depths the weighting
  saturates onto the final block; this is interpretable but does not demonstrate rich multi-depth
  relationships. The LM diagnostic shows a spread across three depths.
- **Memory layers + hippocampus cannot be enabled together yet.** Phase 2 keeps the two Phase 1
  plastic mechanisms separate (`Config.validate` rejects combining them); neural-module
  coordination is left for the phase that introduces module routing.
- **One small synthetic task and one tiny LM scale.** Results are evidence of mechanism, not of
  generality. No larger corpus/model or MPS/Vulkan training claims are made.
- **Exact retrieval is soft attention.** Retrieval can trade off stored entries under capacity
  pressure; the reported range is within capacity (≤16 entries).

## 7. Reproducing

```bash
# from the repository root with requirements.txt installed
python3 -m unittest discover -s tests -v               # 74 unit tests
python3 -m neurogenesis prepare --config configs/tiny.yaml
python3 scripts/run_phase2.py --out results/phase2      # cached stages are reused
python3 scripts/make_phase2_report.py                  # regenerates docs/phase2_report.md
```

Single runs:

```bash
python3 -m neurogenesis train --config configs/episodic_hippocampus.yaml \
    --run-dir runs/episodic_hippocampus_seed0 --set train.seed=0 --set train.device=cpu
python3 -m neurogenesis eval --config configs/episodic_hippocampus.yaml \
    --checkpoint runs/episodic_hippocampus_seed0/checkpoints/last --set train.device=cpu
python3 -m neurogenesis train --config configs/tiny_hippocampus.yaml \
    --run-dir runs/lm_hippocampus_seed0 \
    --init-from results/phase1/runs/tiny_baseline_seed0/checkpoints/last --set train.device=cpu
python3 -m neurogenesis inspect --checkpoint runs/episodic_hippocampus_seed0/checkpoints/last --verify
```

Episodic state save/load is available through `neurogenesis.episodic_state.save_episodic_state` /
`load_episodic_state` (see §5 and `tests/test_hippocampus.py`).

## 8. Phase 3 readiness and backend note

- **Fast/slow weights and consolidation.** The episodic store already holds experience key/value
  codes with a per-stream diff-friendly representation. Phase 3 can add a consolidation objective
  (e.g. reconstructing or predicting from hippocampal reads) that writes useful associations into
  cortex weights, while the existing anchor checkpoints and cortex digest checks provide the
  before/after comparison.
- **Catastrophic-forgetting benchmarks.** The fixed-window bpb + episodic recall harness and the
  frozen-anchor pattern extend naturally to before/after retention tests.
- **Module coordination and routing.** The relationship learner is the current interface for
  weighting cortical modules; Phase 4/5 can generalise it from tapped depths to modules/experts.
- **Backend note.** Vulkan was discussed as a possible later performance backend. It is not
  implemented or evaluated in Phase 2; the reference remains deterministic CPU, with MPS as a
  best-effort accelerator. A Vulkan (or other accelerator) backend and its determinism/throughput
  trade-offs are deferred to later performance work.


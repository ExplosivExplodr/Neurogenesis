# Neurogenesis — Phase 1 Report

Generated: 2026-12-18T10:27:14+00:00  ·  package `neurogenesis 0.1.0`

## 1. Scope

Phase 1 established the substrate for Neurogenesis: a baseline decoder-only transformer (the *cortex*),
identity-preserving memory layers attached as gated residual side paths, a versioned
persistent checkpoint format, and reproducible benchmarks. Hippocampus, continual learning
(fast/slow weights, consolidation) and dynamic architecture are explicitly **out of scope**.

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
| 1 | Baseline trains from scratch; validation metric recorded | DONE | 3 seeds, §4.2 |
| 2 | Memory layers insert with exact identity behaviour | PASS | `tests/test_memory.py::test_insertion_is_exactly_identity` (max abs logit diff = 0.0) |
| 3 | Gate gradients nonzero at insertion; gates actually learn | PASS | unit test + §4.3 gate values |
| 4 | Baseline weights unchanged while memory trains | PASS | digest check in every memory run (`cortex_intact`) |
| 5 | Save → restart → load restores identical predictions | PASS | fresh-process reload, max |Δ| = 0.00e+00 (§4.5) |
| 6 | Interrupted + resumed run equals uninterrupted run (CPU) | PASS | 150 + 250 steps vs 400 uninterrupted, bitwise weights equal (§4.5) |
| 7 | Fixed-seed runs reproduce on the reference environment | PASS | full repeated CPU run, bitwise equal (§4.5) |
| 8 | Multiple seeds, spread, and computational overhead reported | DONE | 3 seeds, §4.1–4.4 |
| 9 | Unit test suite passes | PASS | `python3 -m unittest discover -s tests` |

## 2. Data and evaluation protocol

- **Corpus**: TinyStoriesV2-GPT4 (`roneneldan/TinyStories`), Hugging Face revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`.
- **Train subset**: first 32 MiB of the official train file, truncated back to the last complete `<|endoftext|>` boundary → 40,940 documents, 8,320,676 tokens, 32,923,688 text bytes.
- **Validation**: complete official valid file → 27,630 documents, 5,580,147 tokens, 22,077,118 text bytes.
- **Tokenizer**: byte-level BPE trained only on the train subset, vocab 4096 (requested 4096), EOS id 0 (counts as 0 text bytes).
- **Fingerprint**: `5bf40b8d8dab67350a7069d0368f5c3d98e7ab7d13b2f681defd1b885b34b4fb` (sha256 over revision, tokenizer hash, train/valid file hashes and counts). Every prepared file is checksum-verified on load and every checkpoint records this fingerprint.
- **Metric**: validation bits per byte, `bpb = Σ nats / ln(2) / Σ target text bytes`, over 64 fixed non-overlapping 256-token windows from the start of the valid stream (`eval_windows: 64`).
- **Synthetic task**: associative recall — 8 keys, 3 unique key→value pairs, sequence `k1 v1 k2 v2 k3 v3 Q k_q`, predict `v_q`. Accuracy and loss over 1024 fixed held-out samples (generator seeded independently of the model). Chance level is 1/8 = 12.5% among value tokens.

## 3. Models

- **Tiny cortex** (`configs/tiny.yaml`): decoder-only transformer, pre-norm RMSNorm, RoPE, SwiGLU, tied embeddings, 1,377,408 parameters. Train: 400 steps × 32 × 256 = 3,276,800 tokens, AdamW, lr 3e-3, 40-step warmup, cosine decay to 10%.
- **Memory layers** (`configs/tiny_memory.yaml`): inserted after blocks 1 and 3, 73,984 trainable parameters (5.10% of the combined model). Each layer is `h' = h + g ⊙ M(h)`, where `M` is a slot memory with 64 slots (keys dim 64, values dim 128) and `g` is a per-channel gate initialised to zero. The cortex anchor is frozen; only gates and slot memory train for 350 further steps (lr 3e-3).
- **Synthetic models** (`configs/synthetic_baseline.yaml`, `configs/synthetic_memory.yaml`): 2 layers, d_model 64, 83,392 baseline parameters; memory variant adds a single memory layer at depth 1 (9,280 memory parameters). 6000 steps × 64 × 8 tokens.

## 4. Results

### 4.1 Size and throughput probes

| Probe | Device | Kind | Params | ms / step | Tokens / s |
|---|---|---|---:|---:|---:|
| `small_baseline_cpu` | cpu | baseline | 6,163,712 (mem 0) | 229.7 | 17,829 |
| `small_baseline_mps` | mps | baseline | 6,163,712 (mem 0) | 185.2 | 22,112 |
| `tiny_baseline_cpu` | cpu | baseline | 1,377,408 (mem 0) | 173.4 | 47,232 |
| `tiny_baseline_mps` | mps | baseline | 1,377,408 (mem 0) | 139.6 | 58,682 |
| `tiny_memory_full_mps` | mps | plastic | 1,451,392 (mem 73,984) | 146.0 | 56,106 |

On MPS, adding the memory layers and training all parameters raises the median step time from 139.6 ms to 146.0 ms (+4.6%) at batch 32 × 256 tokens.
The larger preset (`configs/small.yaml`, 6.16M parameters, 6 layers, d_model 256) measures 185.2 ms/step (batch 16 × 256) on MPS; it was probed only, not trained for Phase 1.

### 4.2 Language modeling — baseline cortex

| Seed | Val loss | Val bpb | Best bpb | Final train loss | Tokens seen | Wall time (s) |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 2.8844 | 1.0347 | 1.0347 | 2.8502 | 3,276,800 | 72.5 |
| 1 | 2.8812 | 1.0336 | 1.0336 | 2.9084 | 3,276,800 | 74.3 |
| 2 | 2.8790 | 1.0328 | 1.0328 | 2.8661 | 3,276,800 | 73.7 |
| **mean ± sd** | **2.8815 ± 0.0027** | **1.0337 ± 0.0010** | | | | |

Training is still in the cosine-decay tail at 400 steps (final LR ≈ 3e-4). For reference, predicting uniformly over the 4096-token vocabulary costs 12 bits per byte; the baseline is at ≈1.03 bpb, so it has clearly learned, while absolute quality is modest by design — the point is a learning, reproducible baseline, not a strong LM.

### 4.3 Language modeling — identity-preserving memory layers on frozen anchors

Each memory run starts from the corresponding baseline seed's final checkpoint (the immutable anchor), freezes the cortex, and trains only the memory layers and gates for 350 steps on the same data budget.

| Seed | Anchor bpb (step 400) | After memory training bpb | Δ bpb | Anchor train loss | Memory train loss | Gate abs max (depth 1 / 3) | Cortex intact |
|---|---:|---:|---:|---:|---:|---|---|
| 0 | 1.0347 | 1.0336 | -0.0011 | 2.8502 | 2.8092 | 0.123 / 0.117 | yes |
| 1 | 1.0336 | 1.0317 | -0.0019 | 2.9084 | 2.8167 | 0.104 / 0.108 | yes |
| 2 | 1.0328 | 1.0316 | -0.0012 | 2.8661 | 2.8152 | 0.102 / 0.108 | yes |
| **mean ± sd** | **1.0337 ± 0.0010** | **1.0323 ± 0.0011** | **-0.0014 ± 0.0005** | | | | |

**Reading this diagnostic.** The gates are verified to move away from zero and the cortex digest is identical before and after memory training, so the mechanism trains and the baseline is preserved. Validation bpb decreased on every seed (mean Δ -0.0014 ± 0.0005), i.e. the gated memory side path produced a small but consistent improvement on the frozen anchor's validation windows. The change is small and measured on the same 64 fixed validation windows after 350 memory-only steps at tiny scale; it is a diagnostic of the mechanism, **not** a claim that Phase 1 achieves continual learning or improved language modeling in general. Two structural facts limit what this table can show:

1. With `g = 0` at insertion, `dL/dM(h) = g · dL/dh' = 0`: the memory module itself receives **no gradient** until the gate has moved away from zero. Only the gate learns at first (gate gradient is nonzero), then the module follows.
2. Training only 73,984 memory parameters for 350 steps cannot move the frozen cortex's representations; any effect is mediated solely by the zero-initialised gates.

### 4.4 Synthetic associative recall

| Seed | Baseline accuracy | Baseline loss | Memory accuracy | Memory loss | Memory params |
|---|---:|---:|---:|---:|---:|
| 0 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 9,280 |
| 1 | 0.4443 | 0.9437 | 0.4492 | 0.9437 | 9,280 |
| 2 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 9,280 |
| **mean ± sd** | **0.8148 ± 0.3208** | **0.3146 ± 0.5449** | **0.8164 ± 0.3180** | **0.3146 ± 0.5448** | |

Baseline solved the task (≥ 99% accuracy) on 2/3 seeds; the memory variant on 2/3. Seeds that did not solve it plateaued at partial recall, showing this task is sensitive to optimisation seed at this budget. Baseline and memory variants land at the same per-seed outcome, so the benchmark demonstrates that the evaluation detects recall capability and compares the variants under identical conditions; it does not show a memory-layer advantage on this task. A harder variant (more pairs / more keys) is the natural follow-up.

### 4.5 Persistence and reproducibility verification (CPU reference)

| Check | Result | Detail |
|---|---|---|
| Repeat full baseline run, seed 0 | PASS | weights bitwise equal = True, metrics equal = True, max |Δw| = 0.00e+00 |
| Interrupt at step 150 from saved checkpoint, resume to 400 | PASS | weights bitwise equal = True, metrics equal = True, max |Δw| = 0.00e+00 |
| Fresh-process reload via CLI (`inspect`/`eval`) | PASS | exact metrics equal = True, max |Δ loss/bpb| = 0.00e+00 |
| MPS device, 30-step seed-0 repeat | TOLERANCE | not bitwise (False); max |Δw| = 1.78e-05, |Δ val loss| = 3.10e-06, |Δ bpb| = 1.11e-06; `embedding_dense_backward_mps` has no deterministic kernel |
| Unit tests | PASS | `python3 -m unittest discover -s tests` → Ran 43 tests in 0.720s, exit 0 |

The CPU reference environment is used for all reference runs because it is bitwise reproducible. MPS is faster for the tiny model but is not bit-exact across runs; accelerators are treated as best-effort and judged with explicit tolerances.

Checkpoint integrity: every load recomputes sha256 for `model.safetensors` and `train_state.pt`, enforces `format_version`, step, and weights must match in keys and shapes. Unit tests cover corrupted bytes, truncated/missing files, unsupported versions, key/shape mismatches, atomic overwrite, and RNG restoration.

## 5. Limitations and what was not established

- **No intelligence claim.** The tiny cortex is undertrained (~3.3M tokens); bpb numbers are baseline evidence only.
- **Memory layers are a Phase 1 mechanism, not plasticity.** They are trainable slot memories with gates — no fast weights, no consolidation, no hippocampus, no routing.
- **No continual-learning result.** Freezing the cortex and training memory for 350 steps is a diagnostic that the insertion path trains and preserves the anchor; it is not an evaluation of learning over time.
- **Synthetic recall task is seed-sensitive and does not separate the variants.** Both land at the same per-seed outcomes; it shows the metric works but not a memory advantage.
- **One scale, one architecture family.** Results do not test scaling or other tokenizers.
- **MPS is not bitwise deterministic** for the same seed; tolerances are reported above. CPU is the reference.
- **Data drift protection** relies on the pinned Hugging Face revision plus stored file hashes; the raw downloads are cached under `artifacts/raw/` and the prepared copy under `artifacts/data/tinystories_v4096/`.

## 6. Reproducing

```bash
# from the repository root, Python environment from requirements.txt
python3 -m unittest discover -s tests -v          # 43 unit tests
python3 -m neurogenesis prepare --config configs/tiny.yaml
python3 scripts/run_phase1.py --out results/phase1  # ~10 min on CPU; cached stages are reused
python3 scripts/make_phase1_report.py             # regenerates docs/phase1_report.md
```

Single runs:

```bash
python3 -m neurogenesis train --config configs/tiny.yaml --run-dir runs/my_baseline --set train.seed=0 --set train.device=cpu
python3 -m neurogenesis train --config configs/tiny_memory.yaml --run-dir runs/my_memory \
    --init-from runs/my_baseline/checkpoints/last --set train.device=cpu
python3 -m neurogenesis eval --config configs/tiny.yaml --checkpoint runs/my_baseline/checkpoints/last --set train.device=cpu
python3 -m neurogenesis inspect --checkpoint runs/my_baseline/checkpoints/last --verify
python3 -m neurogenesis probe --config configs/tiny.yaml --device mps
```

Artifacts: prepared data and raw downloads under `artifacts/` (gitignored); benchmark runs, per-stage summaries and `results.json` under `results/phase1/`; the report at `docs/phase1_report.md`.

## 7. Phase 2 readiness

The interfaces Phase 2 depends on are in place:

- `PlasticLM.cortex` is a self-contained `TransformerLM` with frozen, loadable weights → the hippocampus can be a separate network holding references to cortex representations and memory slots without touching cortex parameters.
- Memory layers expose `depths`, `MemoryModule` slots/keys and `gate_values()` → retrieval and routing experiments can read and update these slots independently of the LM head.
- Checkpoints separate cortex and memory parameters by namespace (`cortex.*`, `memory.*`), carry a data fingerprint, and support atomic rollback-safe replacement → Phase 4 architecture proposals can be evaluated against an anchor.
- Benchmark driver and report are scripted → new mechanisms plug into the same fixed-window bpb + synthetic recall harness.

Open items deliberately left for later phases: a harder recall variant, larger-scale runs, hippocampus network, fast/slow weight consolidation, and structural growth.


# Phase 1 — Usage and Layout

Quick reference for the Phase 1 implementation. Results and discussion live in
[`phase1_report.md`](phase1_report.md).

## Layout

```text
configs/                 YAML presets (tiny, tiny_memory, small, synthetic_*)
neurogenesis/
  config.py              typed + validated config, YAML load, `--set` overrides
  seeding.py             seeding, determinism, RNG snapshots, device selection
  paths.py               artifacts/data directory layout
  data/
    prepare.py           pinned TinyStories download, tokenizer, token files, fingerprints
    lm.py                memmap loading, deterministic per-step batch sampling, eval windows
    synthetic.py         associative-recall task generator
  model/
    transformer.py       baseline cortex: RMSNorm, RoPE, causal attention, SwiGLU
    memory.py            MemoryModule, zero-gated MemoryLayer, PlasticLM, cortex freeze/load
  checkpoint.py          versioned, checksummed, atomic save / validated load
  eval.py                validation loss + bits-per-byte, synthetic recall accuracy
  train.py               training loop ("full" and frozen-cortex "memory" modes), resume
  bench.py               parameter + throughput probe
  cli.py                 python -m neurogenesis <prepare|train|eval|inspect|probe>
scripts/
  run_phase1.py          full benchmark matrix + verification (cached, resumable)
  make_phase1_report.py  builds docs/phase1_report.md from results/phase1/results.json
tests/                   unittest suite (43 tests)
docs/                    report + this file
```

## Identity-preserving memory layers

```text
h' = h + g ⊙ M(h)          # g is a per-channel gate initialised to zero
```

- `M` is a slot memory: `w_q(h)` attends over `n_slots` learned keys, reads the
  matching values, `w_o` projects back to `d_model`.
- At insertion `g = 0`, so `PlasticLM` reproduces the baseline logits **exactly**
  (max abs difference 0.0).
- `PlasticLM.load_cortex_state_dict()` loads an anchor checkpoint into
  `model.cortex` with strict key/shape checks; memory parameters live under the
  separate `memory.*` namespace.
- In `train.mode: memory` the cortex is frozen (`requires_grad=False`), the
  cortex digest is checked before and after training, and only `memory.*`
  parameters enter the optimizer.
- Consequence of the zero gate: at insertion `dL/dM = g · dL/dh' = 0`, so the
  memory module only starts receiving gradient after the gate has moved away
  from zero. The gate gradient itself is nonzero at insertion (tested).

This is the Phase 1 mechanism only — not the fast-weight / consolidation
machinery planned for Phase 3.

## Checkpoints

A checkpoint directory contains:

| File | Content |
|---|---|
| `meta.json` | format version, kind (`baseline` / `plastic`), trainable scope, step, tokens seen, full config, data fingerprint, metrics, sha256 + size of each file |
| `model.safetensors` | full state dict (`cortex.*`, `memory.*` when present) |
| `train_state.pt` | optimizer, scheduler, RNG states, last metrics, extra fields |

`save_checkpoint` writes into a sibling temporary directory, fsyncs files, then
swaps it into place; a crash never leaves a partial checkpoint at the target
path. Loading verifies format version, file sizes and sha256 checksums, then
checks key/shape compatibility before copying anything into the model.

`python -m neurogenesis inspect --checkpoint <dir> --verify` verifies without
loading; `eval` reloads in a fresh process.

## Commands

```bash
# unit tests (CPU, <1s)
python3 -m unittest discover -s tests -v

# prepare data: first 32 MiB of TinyStoriesV2-GPT4 train + full valid, BPE-4096 tokenizer
python3 -m neurogenesis prepare --config configs/tiny.yaml

# baseline
python3 -m neurogenesis train --config configs/tiny.yaml \
    --run-dir runs/tiny_baseline_seed0 --set train.seed=0 --set train.device=cpu

# memory layers on the frozen anchor
python3 -m neurogenesis train --config configs/tiny_memory.yaml \
    --run-dir runs/tiny_memory_seed0 \
    --init-from runs/tiny_baseline_seed0/checkpoints/last --set train.device=cpu

# evaluate / inspect
python3 -m neurogenesis eval --config configs/tiny.yaml \
    --checkpoint runs/tiny_baseline_seed0/checkpoints/last --set train.device=cpu
python3 -m neurogenesis inspect --checkpoint runs/tiny_baseline_seed0/checkpoints/last --verify

# size / throughput probe
python3 -m neurogenesis probe --config configs/tiny.yaml --device mps

# full Phase 1 matrix + verification + report
python3 scripts/run_phase1.py --out results/phase1
python3 scripts/make_phase1_report.py
```

`--set section.key=value` overrides any config field (values parsed as YAML
scalars); unknown keys and invalid combinations are rejected.

## Reproducibility notes

- All reference runs use `train.device=cpu`, where `torch.use_deterministic_algorithms(True)`
  yields bitwise-identical weights and metrics for the same seed, and bitwise-identical
  results for an interrupted + resumed run versus an uninterrupted one.
- MPS has no deterministic `embedding_dense_backward_mps` kernel; fixed-seed MPS runs
  agree only within a small tolerance (measured in the report), so they are never used
  for reference claims.
- Training batches are a pure function of `(seed, step)` via a dedicated generator, so
  there is no sampler state to lose on resume; RNG state for dropout is still saved.
- Prepared data is fingerprinted (revision + file hashes) and re-verified on load;
  checkpoints store the data fingerprint and refuse to resume against different data.

## Data footprint

- `artifacts/raw/`: cached downloads (32 MiB train prefix, 22.5 MB valid file).
- `artifacts/data/tinystories_v4096/`: tokenizer, token streams, per-token byte counts, `meta.json` (~40 MB).
- `results/phase1/`: run directories with checkpoints and metrics, cached summaries, `results.json`.

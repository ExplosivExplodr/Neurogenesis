# Phase 2 — The Hippocampus: Usage and Layout

Quick reference for the Phase 2 implementation. Results and discussion live in
[`phase2_report.md`](phase2_report.md).

## Layout additions

```text
neurogenesis/model/hippocampus.py   Hippocampus, HippocampalLM (taps, relationship fusion,
                                    associative slots, episodic store, feedback gate)
neurogenesis/model/transformer.py   TransformerLM.encode(idx, tap_depths) -> (h, taps)
neurogenesis/data/episodic.py       episodic paired-associate stream generator
neurogenesis/eval.py                evaluate_episodic(..., memory_control="none"|"shuffle")
neurogenesis/episodic_state.py      save_episodic_state / load_episodic_state (checksummed)
neurogenesis/config.py              HippocampusConfig; train.mode: full | memory | hippocampus
neurogenesis/train.py               HippocampalLM training path, episodic loss, cortex freeze
scripts/run_phase2.py               Phase 2 benchmark matrix + verification (cached)
scripts/make_phase2_report.py       builds docs/phase2_report.md
configs/episodic_baseline.yaml      cortex baseline on the episodic task
configs/episodic_hippocampus.yaml   cortex + hippocampus on the episodic task
configs/tiny_hippocampus.yaml       TinyStories LM diagnostic on frozen Phase 1 anchors
tests/test_hippocampus.py           model mechanics, identity, gradients, persistence
tests/test_episodic.py              task generator, evaluation, training, resume
```

## Architecture summary

```text
cortex taps h_l (blocks in tap_depths)
  -> per-depth projections P_l and scalar scores s_l
  -> alpha = softmax_l s_l(P_l h_l),  z_t = sum_l alpha_{t,l} P_l h_{t,l}
  -> key_net(z_0), value_net(z_1) for experiences;  query_net(z_last) for queries
  -> episodic store: per-stream (keys, values), append-only, capacity n_slots
  -> read = W_a * associative_read(query) + W_e * episodic_read(query)
  -> feedback to cortex:  h' = h + gate * out_proj(read),  gate initialised to 0
```

- **Per-token LM path** (`HippocampalLM.forward`): every position reads the learned
  associative slots; feedback is added to the final hidden state.
- **Episodic path**: `encode_experiences([key, value])` → `write_experiences` (per
  stream) → `query_with_feedback([<query>, key])`. The retrieved code is fed back at
  the last position only.
- **Identity at insertion**: `gate = 0` reproduces the cortex logits exactly on both
  paths. Gradient at `gate = 0` reaches the gate (not the memory module); once the
  gate is nonzero all hippocampal parameters receive gradient.
- **Frozen cortex**: `train.mode=hippocampus` freezes `cortex.*`, trains only
  `hippocampus.*`, and verifies the cortex digest before/after training.

Config constraints (validated in `Config.validate`):
- `memory.enabled` and `hippocampus.enabled` cannot be combined in Phase 2.
- `tap_depths` must be unique, in `[0, n_layers)`, non-empty when enabled.
- `use_associative` requires `n_assoc > 0`; at least one of `use_episodic` /
  `use_associative` must be true.
- Episodic data: `vocab_size = episodic_keys + episodic_values + 1`,
  `train.seq_len = 2`, `episodic_pairs <= hippocampus.n_slots` when episodic is on.

## Persistence

- **Parameters**: saved by the existing checkpoint format. `kind` is `"hippocampal"`;
  `trainable` is `"all"` (joint) or `"hippocampus"` (frozen cortex); keys are
  `cortex.*` and `hippocampus.*`. Checksums / format version / shape checks are
  unchanged from Phase 1.
- **Episodic state**: runtime-written experience codes live outside parameters:

  ```python
  from neurogenesis.episodic_state import save_episodic_state, load_episodic_state

  meta = save_episodic_state("runs/exp_state", model.hippocampus)
  load_episodic_state("runs/exp_state", other_model.hippocampus)
  ```

  The directory holds `episodic.safetensors` + `meta.json` (format version, `d_h`,
  stream/entry counts, sha256, byte size). Writes are atomic; load validates format,
  size, checksum, and `d_h`.

## Commands

```bash
# unit tests (CPU, ~1s)
python3 -m unittest discover -s tests -v

# episodic paired-associate recall: baseline and hippocampus
python3 -m neurogenesis train --config configs/episodic_baseline.yaml \
    --run-dir runs/episodic_baseline_seed0
python3 -m neurogenesis train --config configs/episodic_hippocampus.yaml \
    --run-dir runs/episodic_hippocampus_seed0

# ablations
python3 -m neurogenesis train --config configs/episodic_hippocampus.yaml \
    --run-dir runs/ep_noep --set hippocampus.use_episodic=false
python3 -m neurogenesis train --config configs/episodic_hippocampus.yaml \
    --run-dir runs/ep_noassoc --set hippocampus.use_associative=false

# LM diagnostic on a frozen Phase 1 anchor
python3 -m neurogenesis train --config configs/tiny_hippocampus.yaml \
    --run-dir runs/lm_hippocampus_seed0 \
    --init-from results/phase1/runs/tiny_baseline_seed0/checkpoints/last --set train.device=cpu

# evaluate / inspect
python3 -m neurogenesis eval --config configs/episodic_hippocampus.yaml \
    --checkpoint runs/episodic_hippocampus_seed0/checkpoints/last
python3 -m neurogenesis inspect \
    --checkpoint runs/episodic_hippocampus_seed0/checkpoints/last --verify

# full Phase 2 matrix + verification + report
python3 scripts/run_phase2.py --out results/phase2      # ~4 min on CPU; cached stages reused
python3 scripts/make_phase2_report.py
```

`run_phase2.py` reuses the Phase 1 TinyStories anchors from `results/phase1` when they
exist and match the fingerprint/config; otherwise it retrains them into
`results/phase2` (`--anchors phase1` requires the Phase 1 ones, `--anchors retrain`
always retrains).

## What is deliberately not here

- No consolidation into cortical weights (fast/slow weights are Phase 3); episodic
  state stays in the hippocampal buffer.
- No hippocampus + Phase 1 memory-layer combination, no module routing, no
  architecture growth.
- No Vulkan or other backend work; the reference is deterministic CPU.

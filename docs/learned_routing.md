# Learned routing on six Phase 6 checkpoints

Run `python -m scripts.run_learned_routing` from the repository root after
reproducing the two 30-cycle arms in [the follow-up](phase6_followup.md).
Use a fresh `--out` directory. The command evaluates one additional copy
proposal per model and reloads each accepted checkpoint. It leaves the
original checkpoints intact.

## Independent audit

Each row compares the candidate to its own original checkpoint on 2,048
examples per rule (seed 88244, shared across rows). The old-rule columns
report accuracy changes in percentage points. Gate values are the new
expert's mean sigmoid output on a 0–1 scale, averaged over both old rules.
The last column uses the original validation split, never this audit.

| Checkpoint | Expert steps | Router iterations | Copy accuracy | Recall change | First change | Old gate, all tokens | Old gate, answer | Copy gate, answer | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| long-0 | 250 | 58 | 100.0000% | +0.0000 | +0.0000 | 3.19e-09 | 2.55e-08 | 0.9999983 | accepted |
| long-1 | 230 | 49 | 100.0000% | +0.0000 | +0.0000 | 2.72e-07 | 2.18e-06 | 0.9999996 | accepted |
| long-2 | 260 | 68 | 100.0000% | +0.0000 | +0.0000 | 3.17e-11 | 2.53e-10 | 0.9999993 | accepted |
| backtrack-0 | 220 | 55 | 100.0000% | +0.0000 | +0.0000 | 5.96e-09 | 4.76e-08 | 0.9999998 | accepted |
| backtrack-1 | 270 | 62 | 99.0723% | +0.0000 | +0.0000 | 1.68e-05 | 0.000135 | 0.9999999 | accepted |
| backtrack-2 | 180 | 57 | 100.0000% | +0.0000 | +0.0000 | 9.54e-11 | 7.63e-10 | 0.9999974 | accepted |

## Protocol and limits

- All six starting checkpoints scored zero on copy. They represent three seeds
  in two related arms. Only backtrack-2 needed a fourth expert slot to keep
  all existing experts frozen. This is a capacity change for that trial.
- Only a 32-dimensional key and a bias initialized at −8 are trainable during
  gate fitting. A logistic classifier reads cumulative normalized frozen
  hippocampal projections, before the associative read. It uses task IDs as
  training labels on 240 generated replay batches of 16. Inference uses no
  task ID or conditional check of marker values. Inputs still contain the
  synthetic rule markers. This does not demonstrate unmarked text routing.
- The new gate is excluded from balancing. The expert trains with its learned
  gate and batches of 64. Every ten steps a fresh 512-example probe checks
  copy accuracy. Three consecutive scores of at least 99% stop training, with
  a 300-step cap. The original Phase 6 decision function, peak protections,
  two-point tolerance and checkpoint-specific backtracking settings apply.
- This was the third exploratory run. The first used forced routing during
  expert training and showed a gap after integration. The second used learned
  routing with batches of 16 and four of six trials reached the stopping
  criterion. The third increased the expert batch size only, at higher cost.
  The original test was inspected during development. The separate audit
  above was added for the third run and was not used for training or selection.

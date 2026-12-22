# Phase 6 — Continual learning with reversible expert growth

Can the Phase 5 model add a skill without losing an earlier one? This experiment
revisits three rules over nine cycles. It freezes the original transformer,
updates a specialist and its router in a separate candidate, and keeps only
changes that pass validation. Every cycle ends with a checkpoint reload.

**Result.** The adaptive model improved mean test accuracy from 30.64% to
48.09%. Outcomes varied widely. Only one of the three seeds retained a working
specialist for the third rule. These results support further experiments with
controlled growth. They do not establish open-ended self-improvement.

## Run it

Use Python 3.11+ with the project dependencies installed. The benchmark runs on
CPU and generates its own examples. From the repository root, run

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python scripts/run_phase6.py --seeds 0 1 2 --cycles 9 --steps 200 --out results/phase6
```

For a quick pipeline check, use a separate output directory.

```bash
python scripts/run_phase6.py --seeds 0 --cycles 3 --steps 2 --modes adaptive --out results/smoke6
```

Add `--resume` to the original command to recover from a completed cycle or
increase `--cycles` to extend the run. Keep the mode, seed, training budget,
configuration and tolerance fixed. Use only trusted local checkpoints.
`results.json` summarizes the requested runs and includes per-cycle decisions,
scores, architecture, parameter counts and weight digests. Each
`seedN/MODE/last/` holds a Phase 5-compatible MoE checkpoint, including the
domain assignments, validation peaks and history. Optimizers restart at each
stage. Cycle-specific seeds make recovery independent of previous RNG state.

## Experiment

1. Train the [Phase 5 anchor](../configs/moe_multidomain_anchor.yaml) for 400
   steps on `recall`. All four conditions for a seed share this cortex and the
   same initial expert weights.
2. Repeat `recall → first → repeat` three times. Given three key/value pairs,
   a rule marker and a query key, predict its paired value, the first value,
   or the query key itself. The generator provides the correct answer.
3. Reuse the assigned expert or propose a zero-residual transformer block at
   depth −1 for a new rule. The first assignment uses the initial expert.
   Phase 5 limits growth to three experts and 60,000 parameters per added
   expert. Check that insertion preserves probe logits exactly.
4. Train the target expert alone with its gate forced on for 200 updates.
   Then train the router for 200 updates on newly generated examples from
   exposed rules only, except in the frozen condition. Batches have 64
   examples. The cortex and previously learned non-target experts stay fixed.
5. Evaluate candidates with normal routing on 512 examples per exposed rule
   (validation seed 64101). Require at least 0.1% relative reduction in target
   cross-entropy, lower mean cross-entropy, and accuracy within two percentage
   points of **each** rule's best live validation score, including its score
   before training. Discard rejected candidates and verify the original digest.
6. Score the retained model on a separate fixed stream of 512 examples per
   exposed rule (test seed 64102). Test results never enter the decision.
   Check architecture, weight digest and probe logits after reloading.
   The next cycle uses that reloaded model.

## Results

The reference run used Python 3.12.16 and PyTorch 2.15.0+cpu, one thread per
run. Each seed used the same evaluation streams. Accuracy is the unweighted
mean over rules. Forgetting is each rule's best test accuracy since first
exposure minus its final accuracy, averaged over rules and seeds. A model
that never acquires a skill can have zero forgetting.

| Condition | Seed 0 | Seed 1 | Seed 2 | Mean | Forgetting (pp) | Accepted / 27 |
|---|---:|---:|---:|---:|---:|---:|
| anchor | 31.12% | 30.34% | 30.47% | 30.64% | — | — |
| adaptive | 45.44% | 31.38% | 67.45% | 48.09% | 1.17 | 8 |
| frozen | 31.18% | 30.86% | 30.08% | 30.71% | 0.20 | 5 |
| shared | 30.01% | 31.38% | 29.49% | 30.30% | 0.28 | 5 |
| mlp | 46.61% | 32.16% | 44.73% | 41.17% | 0.95 | 7 |

- **adaptive** allows growth with a trainable hippocampal router.
- **frozen** allows growth with the initial router held fixed. It skips router
  updates, so its compute budget is smaller.
- **shared** retrains one expert for every rule and updates its hippocampal router.
- **mlp** allows growth and replaces the hippocampal router with the Phase 5 MLP.

### Final adaptive models

| Seed | Recall | First | Repeat | Experts | Total parameters | Accepted cycles |
|---|---:|---:|---:|---:|---:|---|
| 0 | 40.23% | 96.09% | 0.00% | 2 | 184,194 | 1, 2 |
| 1 | 44.73% | 49.41% | 0.00% | 1 | 143,073 | 1, 7 |
| 2 | 41.80% | 91.21% | 69.34% | 3 | 225,315 | 1, 2, 4, 9 |

### What the gate caught

On seed 2, cycle 6, the candidate scored 100% on `repeat` and 0% on both
earlier rules on validation. The gate discarded it. At cycle 9 the new
candidate scored 68.55% on `repeat` while retaining 43.55% on `recall` and
89.84% on `first`. This time the model kept the third expert.

The same policy can block useful learning. On seed 1, cycle 2, `first`
reached 97.66%, but `recall` fell to 43.75% against a peak of 46.68%.
The 2.93-point gap exceeded the tolerance. No `first` specialist was
accepted for that seed. The validation threshold also gives no hard bound
on test forgetting. Seed 0 lost 5.66 points of test recall from its peak.

## Scope and next experiment

This is a supervised, fixed-order diagnostic. The loop automates fitting,
acceptance and recovery. The task generator supplies labels and domain
boundaries, and the growth policy assigns one specialist per accepted rule.
The experiment measures continual router adaptation, without learning a new
proposal policy. Different acceptance histories produce different capacities.
Three seeds, nine cycles and a single rule order leave the relative merits
of hippocampal and MLP routing unresolved.

A useful follow-up would counterbalance all six rule orders, fix the number
of experts across router conditions and compare validation tolerances on
development streams before evaluating fresh test streams. Longer runs and
language data are needed to assess durable knowledge beyond these rules.

[Experiment code](../scripts/run_phase6.py) · [Tests](../tests/test_phase6.py) ·
[Phase 5 report](phase5_report.md)

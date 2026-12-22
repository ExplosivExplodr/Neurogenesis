# Phase 6 follow-up | What survived a restart?

**The model still failed the copy rule.** All six 30-cycle runs finished at
0% on `repeat`, including a model with three experts. A lower loss or a new
expert assignment alone cannot certify skill acquisition.

These small CPU experiments use Python 3.12.16, PyTorch 2.15.0+cpu and one
thread. The original [nine-cycle protocol](phase6_report.md) remains the
default. Its training budget and evaluation streams differ from this study.

## Which changes passed validation?

All models start from the Phase 5 recall anchor. A separate scheduling probe
(seed 900000 + zero-based cycle) selects the highest-loss remaining task after
the first three exposures. Each rule gets one turn per sweep. The scheduler sees
generated labels. Decisions use validation loss and peak accuracy, and test
scores are recorded after each decision. Each subsequent cycle starts from a
reloaded checkpoint. The benchmark keeps the cortex frozen.

| 30 cycles per seed | Seed 0 | Seed 1 | Seed 2 | Mean test accuracy | Mean forgetting | Accepted | Final expert counts |
|---|---:|---:|---:|---:|---:|---:|---|
| Anchor | 27.60% | 31.51% | 30.99% | 30.03% | — | — | 1, 1, 1 |
| Full update only | 27.60% | 41.15% | 36.46% | 35.07% | 0.61 pp | 4/90 | 1, 2, 2 |
| With backtracking | 40.89% | 41.15% | 36.72% | 39.58% | 0.61 pp | 12/90 | 2, 2, 3 |

Backtracking tries the full step, then half, a quarter and an eighth of
the expert and router update until one passes the original gate. An added
expert interpolates from its identity initialization. Rejected trials leave
live weights unchanged. Six accepted steps used 1/8, four used 1/2, two
used 1/4. Both arms used 24 updates per training stage and batches of 16.
Backtracking spent more validation passes and retained more parameters.
This comparison was added after inspecting the first arm. Treat it as
exploratory. It needs independent replication with a fresh final holdout.

Across six initial task orders at seed 0 (six cycles, 16 steps per stage),
the fixed three-expert hippocampal, MLP and frozen-router controls averaged
32.60%, 32.20% and 32.29% respectively. Adaptive growth averaged 34.07%.
The fixed controls match expert count. Router sizes differ, and the frozen
arm skips router updates. These are repeated measurements of one seed.

Development used seeds 65101/65102 for validation/scoring. At training seed 0
both 2 pp and 5 pp tolerances rejected every update over nine cycles without
backtracking. The runs above retained 2 pp and used 66101/66102 with 128
examples per rule. Forgetting averages the drop from each rule's best
post-exposure test accuracy. Zero forgetting can coexist with zero learning.

```bash
python scripts/run_phase6.py --study --all-orders --modes fixed fixed_mlp fixed_frozen adaptive --seeds 0 --cycles 6 --steps 16 --batch-size 16 --samples 128 --split test --out results/orders
python scripts/run_phase6.py --study --policy loss --modes adaptive --seeds 0 1 2 --cycles 30 --steps 24 --batch-size 16 --samples 128 --split test --out results/long
python scripts/run_phase6.py --study --policy loss --backtrack --modes adaptive --seeds 0 1 2 --cycles 30 --steps 24 --batch-size 16 --samples 128 --split test --out results/backtrack
```

For the tolerance checks use the second command with `--seeds 0 --cycles 9
--split dev` and `--tolerance 0.02` or `0.05`, each in its own directory.

## Can the model adapt to unlabelled text?

The offline `text` command predicts the next UTF-8 byte. Each distinct file
needs at least 330 bytes. The first 80% trains the model, the next 10% selects
updates and the final 10% measures performance, rounded at byte boundaries.
The first document initializes the cortex for 32 updates. Then that cortex
stays frozen. The router reads embeddings and the first block. Its mean gate
on training examples nominates an expert for reuse. A separate trial can add
an identity adapter. Both trials jointly fit one expert and the router, using
the same sampled batches. The default replay cache regenerates up to 64
windows from previously exposed, non-target training portions per cycle.
It still requires access to the original files.

The winner must reduce target validation bits per byte (BPB) by more than
0.1%, improve the exposed-source mean and stay within 0.02 BPB of each
source's best validation score. If both candidates qualify, lower mean BPB
wins. Test scores never select a winner. Evaluation uses up to 32 windows
of 32 predictions per source, then averages the source means equally.

```bash
python -m neurogenesis text docs/phase1_report.md docs/phase2_report.md docs/phase3_report.md --cycles 12 --seed 0 --out results/text
python -m neurogenesis eval --checkpoint results/text/last --files docs/phase1_report.md docs/phase2_report.md docs/phase3_report.md
```

Repeat for seeds 0, 1 and 2 in separate directories. The controls change
one option each. Lower BPB is better.

| Condition | Seed 0 | Seed 1 | Seed 2 | Mean BPB | Keep / reuse / grow |
|---|---:|---:|---:|---:|---|
| Default | 5.09345 | 5.07704 | 5.13511 | 5.10187 | 32 / 2 / 2 |
| `--router mlp` | 5.09409 | 5.07839 | 5.13805 | 5.10351 | 32 / 3 / 1 |
| `--experts 1` | 5.09370 | 5.07704 | 5.13782 | 5.10285 | 31 / 5 / 0 |
| `--capacity 0` | 5.08983 | 5.07758 | 5.14165 | 5.10302 | 31 / 5 / 0 |

The largest mean difference is below 0.002 BPB. The three related reports
share vocabulary and formatting. None of these results establishes a reliable
router advantage, semantic knowledge retention or open-ended autonomy.
All 12 text and 32 synthetic final checkpoints reproduced their measured
scores after loading. The experiments are under 0.23M parameters.

For either command, use a fresh output location for a new experiment.
To extend training, append `--resume` to the training command and increase
`--cycles`. Keep inputs, order and other settings fixed. `results.json` holds
the trajectory. The latest checkpoint supersedes its predecessor after each
cycle. Archive a separate trusted copy to retain an older recovery point.

## Review criteria for larger runs

The following are proposed safeguards for a future 10–50M parameter study.
The pilot runs above do not implement these additional release criteria.

| Mechanism | Silent failure | Diagnostic | Fallback |
|---|---|---|---|
| Independent targets | Generated answers return through replay as labels | Count samples lacking an external target or reproducible checker | Quarantine every unsupported sample before any persistent update |
| Offline consolidation | Slow updates erase older tasks while the mean improves | Check per-source loss, with temporary memory cleared | Revert to the previous accepted state on a protected-source regression |
| Router isolation | Both the expert and router change, hiding which caused a gain | Compare router-only, expert-only and joint trials on identical batches | Prefer the cheapest passing trial and freeze the other component |
| Capacity monitoring | A popular expert dominates or all gates close | Track raw gate mass, normalized usage by source and forced-expert ablations | Freeze growth and restore routing if specialization and held-out performance both fall |
| Independent promotion | Repeated validation selects noise | Compare paired losses on fresh document blocks, once per promotion | Defer promotion if the gain cannot cover latency and memory cost |
| Skill acquisition | A dormant expert is counted as a skill | Report each rule's accuracy and change from anchor | Keep the skill unverified until it beats its control on fresh examples |

For a slow-weight step of size η with new-task gradient g, the first-order
change in old loss is −η times the inner product of old and new gradients.
Negative alignment predicts interference. Bounded verified replay is the
first control to try. It needs a small example cache and no per-parameter
Fisher snapshot. Check representation drift on fixed probes even when
the cortex is frozen, since changed routing can change downstream states.

A candidate promotion rule is to compare the best non-growing alternative
against growth on the same fresh blocks. Compute paired relative loss
reductions. Require their one-sided 95% lower confidence bound to exceed
a predeclared cost penalty and require every source to pass its separate
retention guard. Estimate uncertainty by resampling independent documents,
not overlapping windows. With too few independent documents, defer the
claim. Calibrate the penalty on the target device before the evaluation.
The dense implementation runs every expert, even with low gate values.

## Compatibility

- `eval` can reconstruct expanded and multi-depth MoE checkpoints using the
  saved configuration. Use `--set train.device=cpu` for a CPU run.
- Phase 3 accepts `continual.replay_capacity` in pairs. The default is
  unlimited, zero disables retention. Only supplied, accepted signals enter
  replay when verification is enabled.
- New language evaluations use target positions to count bytes and report
  `target_positions_v2`. Historical absolute TinyStories BPB needs re-evaluation.
  Sampling now includes the last legal language window, so reproduce older
  training trajectories using their original code revision and separate output
  directories. Avoid reusing old benchmark summary caches.
- The [integration tests](../tests/test_integration.py) cover partial updates,
  frozen restarts, replay, target byte accounting and checkpoint integrity.

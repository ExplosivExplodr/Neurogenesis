# Phase 5 — Dynamic Mixture-of-Experts: Usage and Layout

Quick reference for the Phase 5 implementation. Results and discussion live in
[`phase5_report.md`](phase5_report.md).

## Layout additions

```text
neurogenesis/model/moe.py     MoELM, MoELayer, make_expert, count_expert_params,
                              HippocampalRouter, MLPRouter, CausalContextMixer
neurogenesis/moe.py           evaluate_model, train_expert, train_router,
                              expert_domain_matrix, routing_stats, expert_feasibility,
                              MoEManager, save_moe_checkpoint / load_moe_checkpoint,
                              ExpertRecord
neurogenesis/data/multidomain.py  three-rule multi-domain task (recall / first / repeat)
neurogenesis/config.py        MoEConfig; Config.moe; DataConfig multidomain fields
neurogenesis/eval.py          evaluate_multidomain
neurogenesis/train.py         baseline train() support for data.source='multidomain'
scripts/run_phase5.py         Phase 5 benchmark matrix + verification (cached)
scripts/make_phase5_report.py builds docs/phase5_report.md
configs/moe_specialization.yaml   multi-domain specialization / routing preset
configs/moe_synthetic.yaml        synthetic recall dynamic-creation preset
configs/moe_tiny.yaml             TinyStories dynamic-creation preset
configs/moe_multidomain_anchor.yaml  plain-cortex multi-domain anchor config
tests/test_moe.py             config/data, model/router, training/diagnostics, manager/checkpoints
```

## MoE model

`MoELM(model_cfg, moe_cfg)` wraps a `TransformerLM` cortex in `.cortex` and builds
`MoELayer`s at `moe.depths` (keys `d-1`, `d0`, `d1`, ...; `-1` means before block 0).
Forward order: optional `d-1` MoE on token embeddings, then each base block followed
by its `d<k>` MoE layer if configured.

```text
logits_i = (query(h, taps) . expert_key_i) / sqrt(d_h) + bias_i
gate_i   = sigmoid(logits_i)                      # independent gates
y        = h + sum_i gate_i * (expert_i(h) - h)
```

- **Experts** (`make_expert(kind, model_cfg, moe_cfg)`): `transformer_layer`
  (`ExpandableBlock`, zero output projections), `adapter` (`ResidualAdapter`, zero
  `up`), `memory_layer` (Phase 1 gated slot-memory, gate at 0). Every expert is
  identity-preserving at creation and insertion.
- **Routing**: `HippocampalRouter` (`moe.router="hippocampal"`) runs a Phase 2
  `Hippocampus` (`fuse_taps` over taps at `-1` plus blocks up to the boundary,
  relationship weights, `query_net`, associative `retrieve`), then
  `CausalContextMixer` (causal self-attention + causal prefix-mean + previous-token
  residual), then scores learned expert keys + biases. `MLPRouter` (`moe.router="mlp"`)
  is the control: same mixer/keys, MLP over the boundary hidden state instead of the
  hippocampal path.
- **Architecture methods**: `model.add_expert(layer_id, kind, expert_id=None)`,
  `model.remove_expert(layer_id, expert_id)`, `model.architecture()`,
  `MoELM.from_architecture(model_cfg, moe_cfg, arch)`, `model.expert_stats()`,
  `model.parameter_report()`.
- **Forced routing**: `model.set_routing_override({"d-1": "e1"})`,
  `model.clear_routing_override()`, or per-call `model(idx, force_experts={"d-1": "e1"})`.
  Forced gate is 1 for the named expert and 0 for others (used for isolated expert
  training and the forced-expert matrix).
- **State dict keys**: `cortex.*`, `moe.<layer>.experts.<id>.*`, `moe.<layer>.router.*`.

## Training

```python
from neurogenesis.config import load_config
from neurogenesis.checkpoint import load_checkpoint
from neurogenesis.model import MoELM
from neurogenesis.moe import train_expert, train_router, evaluate_model

cfg = load_config("configs/moe_specialization.yaml")
model = MoELM(cfg.model, cfg.moe)
model.load_cortex_state_dict(load_checkpoint("results/phase5/runs/multidomain_anchor_seed0/checkpoints/last")["state_dict"])

# 1) specialize each expert alone on its domain (cortex/router/other experts frozen)
for i, domain in enumerate(cfg.data.multidomain_domains):
    train_expert(model, "d-1", f"e{i}", cfg, device="cpu",
                 domains=[domain], force_gate=True)

# 2) train only the router on the mixed task
info = train_router(model, cfg, device="cpu")
print(evaluate_model(model, cfg, None, "cpu"))
```

- `train_expert(..., force_gate=True)`: routes gate=1 to the selected expert and
  trains only that expert's parameters (specialization benchmark).
- `train_expert(..., force_gate=False)`: keeps the current router gates and trains
  the expert through its actual gate (used by dynamic creation).
- `train_router`: freezes cortex and experts, trains only router parameters
  (`moe.router_steps`, `moe.router_lr`, cosine warmup) with the task loss plus
  `moe.balance_weight` × (gate-mass penalty + load-balance penalty).

## Diagnostics

- `evaluate_model(model, cfg, data=None, device="cpu")`: returns `score`, `direction`,
  `raw`; for `multidomain` it also returns `raw["per_domain"][name] = {accuracy, loss}`.
- `expert_domain_matrix(model, cfg, device="cpu")`: for each layer, force every expert
  alone (gate 1) and evaluate the configured task.
- `routing_stats(model, cfg, device="cpu")` (multi-domain): per layer and per domain,
  mean gates per expert, argmax share per expert, mean active experts (>0.5 gate) and
  co-activation rate, plus hippocampal relationship weights/tap depths.

## Controlled dynamic expert creation

`MoEManager(model, cfg, device="cpu", data=None, evaluate_fn=None, train_fn=None)`:

- `set_checkpoint_dir(path)` — where accepted `moe` checkpoints are written.
- `rank_proposals(rejected=None)` — the Phase 4 `HippocampalProposer` (adapted to MoE
  kinds/depths via `_structural_view`) ranks `(expert_kind, depth)` candidates;
  `expert_feasibility` filters by `allowed_kinds`, `depths`, per-layer `max_experts`,
  `max_new_params`.
- `validate_proposal(proposal)`: record digests → add expert → verify probe logits
  **bitwise identical** → `train_expert(force_gate=False)` on only the new expert →
  verify cortex + protected digest unchanged → evaluate → accept iff
  `relative_improvement >= moe.min_relative_improvement` (save `moe` checkpoint) →
  otherwise remove expert, restore pre-creation state dict and verify whole-model
  digest and probe logits identical (error otherwise).
- `run(max_rounds=None, max_attempts=None)`: propose/validate until budget/exhaustion.
- `restore(checkpoint_path)`: roll the manager back to any saved `moe` checkpoint.
- `summary()`: architecture, expert stats, params, accepted/attempts, history, proposer stats.

Config constraints (`Config.validate`): `moe.enabled` cannot be combined with
`memory.enabled`, `hippocampus.enabled`, `fast_weights.enabled` or `structural.enabled`;
`moe.depths` in `[-1, model.n_layers)` with no duplicates; `initial_kinds` ⊆
`allowed_kinds`; `max_experts >= len(initial_kinds)`; `router_d_h > 0`;
hippocampal router requires `router_n_assoc > 0`; `seq_len <= max_seq_len`; unknown
kinds/prior keys and negative budgets rejected. `train.train()` refuses `moe.enabled`
models (use `MoEManager` / `MoELM` directly).

## Checkpoints

`save_moe_checkpoint(path, model, cfg, step=..., metrics=..., extra=...)` writes the
standard versioned/checksummed checkpoint directory with `kind="moe"`, architecture
in `train_state.extra.architecture`. `load_moe_checkpoint(path, cfg=None)` validates
the checkpoint, rebuilds the expert architecture with `MoELM.from_architecture`, checks
config consistency if `cfg` is supplied, and loads weights strictly.

## Commands

```bash
# unit tests (CPU, ~2s)
python3 -m unittest discover -s tests -v

# full Phase 5 matrix + verification (~6 min CPU; cached stages reused)
python3 scripts/run_phase5.py --out results/phase5
python3 scripts/make_phase5_report.py
```

## What is deliberately not here

- No top-k sparse gating with normalised softmax (independent sigmoid gates are used so
  expert insertion stays identity-preserving); no shared expert / expert pruning /
  merging / replacement.
- No co-training of the router/experts/cortex after expert creation or router training.
- No integration with hippocampus / fast weights / memory layers / Phase 4 structural
  growth in one model/config.
- No multi-domain language-corpus benchmark; the multi-domain task is a synthetic
  controlled diagnostic.

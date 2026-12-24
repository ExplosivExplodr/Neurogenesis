"""Typed, validated configuration for Neurogenesis (Phases 1-6)."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 4096
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 384
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    dropout: float = 0.0
    tie_weights: bool = True

    def __post_init__(self) -> None:
        if self.vocab_size < 2:
            raise ValueError("model.vocab_size must be >= 2")
        if self.d_model <= 0 or self.n_layers <= 0 or self.n_heads <= 0:
            raise ValueError("model dimensions must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"model.d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("model head dimension must be even for RoPE")
        if self.max_seq_len <= 0 or self.d_ff <= 0:
            raise ValueError("model.max_seq_len and model.d_ff must be positive")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("model.dropout must be in [0, 1)")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


@dataclass
class MemoryConfig:
    """Configuration for the Phase 1 identity-preserving slot-memory layers."""

    enabled: bool = False
    # Post-block indices after which a memory layer is inserted (0-based).
    depths: list[int] = field(default_factory=lambda: [1, 3])
    n_slots: int = 64
    d_mem: int = 64
    gate_init: float = 0.0

    def __post_init__(self) -> None:
        self.depths = [int(d) for d in self.depths]
        if self.enabled:
            if not self.depths:
                raise ValueError("memory.depths must be non-empty when memory is enabled")
            if len(set(self.depths)) != len(self.depths):
                raise ValueError("memory.depths must not contain duplicates")
            if self.n_slots <= 0 or self.d_mem <= 0:
                raise ValueError("memory.n_slots and memory.d_mem must be positive")


@dataclass
class HippocampusConfig:
    """Configuration for the separate hippocampal network (Phase 2).

    The hippocampus reads cortex hidden states at `tap_depths` (block indices),
    fuses them with a learned layer-relationship weighting, and:
      - holds learned associative slots (semantic associations, `n_assoc`),
      - acts as an experience-retrieval store (`n_slots` episodic entries, written
        at runtime via `write_experiences`),
      - feeds a readout back into the cortex through a zero-initialised gate.
    """

    enabled: bool = False
    tap_depths: list[int] = field(default_factory=lambda: [1, 3])
    d_h: int = 64
    n_slots: int = 16
    n_assoc: int = 32
    use_episodic: bool = True
    use_associative: bool = True
    gate_init: float = 0.0

    def __post_init__(self) -> None:
        self.tap_depths = [int(d) for d in self.tap_depths]
        if self.enabled:
            if not self.tap_depths:
                raise ValueError("hippocampus.tap_depths must be non-empty when hippocampus is enabled")
            if len(set(self.tap_depths)) != len(self.tap_depths):
                raise ValueError("hippocampus.tap_depths must not contain duplicates")
            if self.d_h <= 0 or self.n_slots <= 0:
                raise ValueError("hippocampus.d_h and hippocampus.n_slots must be positive")
            if self.n_assoc < 0:
                raise ValueError("hippocampus.n_assoc must be >= 0")
            if self.use_associative and self.n_assoc == 0:
                raise ValueError("hippocampus.use_associative requires hippocampus.n_assoc > 0")
            if not (self.use_episodic or self.use_associative):
                raise ValueError(
                    "hippocampus needs use_episodic or use_associative (or both)"
                )


@dataclass
class FastWeightsConfig:
    """Configuration for residual fast-weight memory layers (Phase 3).

    A fast-weight layer keeps a runtime-written matrix state updated by outer
    products (no gradient descent) and reads it with a learned query:

        F_t = decay * F_{t-1} + v_t (phi(k_t))^T ,  z_t = decay * z_{t-1} + phi(k_t)
        r_t = F_t phi(q_t) / (z_t . phi(q_t))
        h'  = h + gate * W_o(RMSNorm(r_t))

    `depths` uses -1 for "on the token embeddings before block 0" and k (0-based)
    for "after block k".
    """

    enabled: bool = False
    depths: list[int] = field(default_factory=lambda: [-1])
    d_k: int = 32
    decay_init: float = 0.95
    gate_init: float = 0.0
    # Std of the kernel/query/value projection init. Larger than the transformer default so
    # the gated read carries signal (and the zero gate a useful gradient) from the first step.
    init_std: float = 0.2

    def __post_init__(self) -> None:
        self.depths = [int(d) for d in self.depths]
        if self.enabled:
            if not self.depths:
                raise ValueError("fast_weights.depths must be non-empty when enabled")
            if len(set(self.depths)) != len(self.depths):
                raise ValueError("fast_weights.depths must not contain duplicates")
            if self.d_k <= 0:
                raise ValueError("fast_weights.d_k must be positive")
            if not (0.0 < self.decay_init < 1.0):
                raise ValueError("fast_weights.decay_init must be in (0, 1)")
            if self.init_std <= 0:
                raise ValueError("fast_weights.init_std must be positive")


@dataclass
class ContinualConfig:
    """Sequential session consolidation benchmark (Phase 3).

    Each session fixes a random key->value mapping; sessions use disjoint keys.
    Consolidation fits the session's verified associations into the model's slow
    weights, optionally protected against forgetting by EWC / L2-SP / replay.
    """

    method: str = "plain"  # plain | ewc | l2sp | replay | ewc_replay | l2sp_replay
    steps_per_session: int = 400
    batch_size: int = 32
    lr: float = 0.003
    warmup_steps: int = 20
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    ewc_lambda: float = 10.0
    l2sp_lambda: float = 0.1
    fisher_decay: float = 0.5
    verify_signals: bool = True
    replay_capacity: int | None = None  # total pairs, unlimited by default

    def __post_init__(self) -> None:
        methods = ("plain", "ewc", "l2sp", "replay", "ewc_replay", "l2sp_replay")
        if self.method not in methods:
            raise ValueError(f"unknown continual.method: {self.method!r} (choose from {methods})")
        if self.replay_capacity is not None and (
            type(self.replay_capacity) is not int or self.replay_capacity < 0
        ):
            raise ValueError("continual.replay_capacity must be a nonnegative integer or null")
        if self.steps_per_session <= 0 or self.batch_size <= 0 or self.lr <= 0:
            raise ValueError("continual.steps_per_session, batch_size and lr must be positive")
        if self.warmup_steps < 0 or self.warmup_steps > self.steps_per_session:
            raise ValueError("continual.warmup_steps must be in [0, steps_per_session]")
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError("continual.min_lr_ratio must be in [0, 1]")
        if self.ewc_lambda < 0 or self.l2sp_lambda < 0:
            raise ValueError("continual.ewc_lambda and l2sp_lambda must be >= 0")
        if not (0.0 <= self.fisher_decay <= 1.0):
            raise ValueError("continual.fisher_decay must be in [0, 1]")
        if self.weight_decay < 0 or self.grad_clip < 0:
            raise ValueError("continual.weight_decay and grad_clip must be >= 0")


STRUCTURAL_MODULE_TYPES = ("transformer_layer", "adapter", "memory_layer")


@dataclass
class StructuralConfig:
    """Configuration for Phase 4 structural plasticity (controlled growth).

    Growth candidates are new modules inserted into an `ExpandableLM` cortex at a
    base-layer boundary (`after_base_depth`: -1 = before block 0, k = after block k).
    Every new module is identity-preserving at insertion (its output projection is
    zero-initialised), so the model's behaviour is unchanged until the new module
    is trained. The hippocampus-based proposer ranks candidate (type, depth) pairs
    and the validation pipeline accepts a candidate only if it improves the
    validation metric by at least `min_relative_improvement`.
    """

    enabled: bool = False
    allowed_types: list[str] = field(
        default_factory=lambda: ["transformer_layer", "adapter", "memory_layer"]
    )
    # Base-layer boundaries where new modules may be inserted. None = every boundary.
    candidate_depths: list[int] | None = None
    adapter_hidden: int = 128
    memory_n_slots: int = 32
    memory_d_mem: int = 64
    # Controlled module creation: hard budgets for what may be created.
    max_new_params: int = 60000
    max_extra_modules: int = 2
    max_layer_increase: int = 1
    # Training budget for the newly created module (base cortex stays frozen).
    train_steps: int = 350
    batch_size: int = 32
    seq_len: int = 256
    lr: float = 0.003
    warmup_steps: int = 20
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    # Validation / acceptance.
    min_relative_improvement: float = 1e-3
    eval_windows: int = 64
    seed: int = 0
    max_rounds: int = 2
    # Proposer probes the cortex with this batch of inputs to measure depth demand.
    probe_batch_size: int = 8
    probe_seq_len: int = 128
    # Relative prior over module types (updated from validation outcomes at run time).
    type_prior: dict[str, float] = field(
        default_factory=lambda: {"transformer_layer": 1.0, "adapter": 0.7, "memory_layer": 0.5}
    )

    def __post_init__(self) -> None:
        if self.candidate_depths is not None:
            self.candidate_depths = [int(d) for d in self.candidate_depths]
        if self.enabled:
            if not self.allowed_types:
                raise ValueError("structural.allowed_types must be non-empty when enabled")
            unknown = [t for t in self.allowed_types if t not in STRUCTURAL_MODULE_TYPES]
            if unknown:
                raise ValueError(
                    f"unknown structural.allowed_types {unknown}; allowed: {STRUCTURAL_MODULE_TYPES}"
                )
            if len(set(self.allowed_types)) != len(self.allowed_types):
                raise ValueError("structural.allowed_types must not contain duplicates")
            for t, v in self.type_prior.items():
                if t not in STRUCTURAL_MODULE_TYPES:
                    raise ValueError(f"unknown structural.type_prior key {t!r}")
                if float(v) <= 0:
                    raise ValueError("structural.type_prior values must be positive")
            if self.adapter_hidden <= 0 or self.memory_n_slots <= 0 or self.memory_d_mem <= 0:
                raise ValueError("structural module sizes must be positive")
            if self.max_new_params <= 0 or self.max_extra_modules <= 0 or self.max_layer_increase < 0:
                raise ValueError("structural budgets must be positive (max_layer_increase may be 0)")
            if self.train_steps <= 0 or self.batch_size <= 0 or self.seq_len <= 0 or self.lr <= 0:
                raise ValueError("structural training budget fields must be positive")
            if self.warmup_steps < 0 or self.warmup_steps > self.train_steps:
                raise ValueError("structural.warmup_steps must be in [0, train_steps]")
            if not (0.0 <= self.min_lr_ratio <= 1.0):
                raise ValueError("structural.min_lr_ratio must be in [0, 1]")
            if self.weight_decay < 0 or self.grad_clip < 0:
                raise ValueError("structural.weight_decay and grad_clip must be >= 0")
            if self.eval_windows <= 0 or self.max_rounds <= 0:
                raise ValueError("structural.eval_windows and max_rounds must be positive")
            if self.probe_batch_size <= 0 or self.probe_seq_len <= 0:
                raise ValueError("structural probe sizes must be positive")
            if self.min_relative_improvement < 0:
                raise ValueError("structural.min_relative_improvement must be >= 0")


@dataclass
class MoEConfig:
    """Configuration for Phase 5 dynamic Mixture-of-Experts.

    A `MoELM` wraps a frozen-or-trainable `TransformerLM` cortex and places
    gated residual expert mixtures after selected base blocks (`depths`). Each
    expert is an identity-preserving residual module (`adapter`,
    `memory_layer` or `transformer_layer`) with its own routing gate:

        y = h + sum_i gate_i(x) * (expert_i(h) - h)

    `gate_i` is an independent sigmoid of a routing logit, so adding a new
    expert (whose residual delta is exactly zero at insertion) leaves the
    model's output bitwise unchanged regardless of the routing logits.

    Routing logits come from a `HippocampalRouter` (Phase 2 `Hippocampus` tap
    fusion + associative read + learned expert keys) by default; `router="mlp"`
    is a plain-hidden-state control. Dynamic expert creation is governed by
    `MoEManager` using the same validation/rollback discipline as Phase 4.
    """

    enabled: bool = False
    # Base-layer boundaries where an MoE layer is placed (-1 = before block 0, k = after block k).
    depths: list[int] = field(default_factory=lambda: [-1])
    allowed_kinds: list[str] = field(
        default_factory=lambda: ["adapter", "memory_layer", "transformer_layer"]
    )
    # Expert kinds created at construction (one split per depth).
    initial_kinds: list[str] = field(default_factory=lambda: ["adapter"])
    adapter_hidden: int = 128
    memory_n_slots: int = 32
    memory_d_mem: int = 64
    router: str = "hippocampal"  # "hippocampal" | "mlp"
    router_d_h: int = 32
    router_n_assoc: int = 8
    # Weight of the router regularizers (gate-mass + load-balance penalties).
    balance_weight: float = 0.0
    # Controlled creation budgets (per layer total experts, per-expert params).
    max_experts: int = 2
    max_new_params: int = 60000
    max_rounds: int = 1
    # Training budget for a newly created expert (everything else stays frozen).
    train_steps: int = 350
    batch_size: int = 32
    seq_len: int = 256
    lr: float = 0.003
    warmup_steps: int = 20
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    # Router-only training budget (used by the specialization benchmark).
    router_steps: int = 300
    router_lr: float = 0.01
    router_warmup_steps: int = 20
    # Validation / acceptance.
    min_relative_improvement: float = 1e-3
    eval_windows: int = 64
    seed: int = 0
    probe_batch_size: int = 8
    probe_seq_len: int = 128
    kind_prior: dict[str, float] = field(
        default_factory=lambda: {"adapter": 1.0, "memory_layer": 0.7, "transformer_layer": 0.5}
    )

    def __post_init__(self) -> None:
        self.depths = [int(d) for d in self.depths]
        if self.enabled:
            if not self.depths:
                raise ValueError("moe.depths must be non-empty when enabled")
            if len(set(self.depths)) != len(self.depths):
                raise ValueError("moe.depths must not contain duplicates")
            if not self.allowed_kinds:
                raise ValueError("moe.allowed_kinds must be non-empty when enabled")
            unknown = [k for k in self.allowed_kinds if k not in STRUCTURAL_MODULE_TYPES]
            if unknown:
                raise ValueError(
                    f"unknown moe.allowed_kinds {unknown}; allowed: {STRUCTURAL_MODULE_TYPES}"
                )
            if len(set(self.allowed_kinds)) != len(self.allowed_kinds):
                raise ValueError("moe.allowed_kinds must not contain duplicates")
            if not self.initial_kinds:
                raise ValueError("moe.initial_kinds must be non-empty when enabled")
            bad_init = [k for k in self.initial_kinds if k not in self.allowed_kinds]
            if bad_init:
                raise ValueError(
                    f"moe.initial_kinds {bad_init} must be a subset of moe.allowed_kinds"
                )
            for k, v in self.kind_prior.items():
                if k not in STRUCTURAL_MODULE_TYPES:
                    raise ValueError(f"unknown moe.kind_prior key {k!r}")
                if float(v) <= 0:
                    raise ValueError("moe.kind_prior values must be positive")
            if self.router not in ("hippocampal", "mlp"):
                raise ValueError("moe.router must be 'hippocampal' or 'mlp'")
            if self.adapter_hidden <= 0 or self.memory_n_slots <= 0 or self.memory_d_mem <= 0:
                raise ValueError("moe module sizes must be positive")
            if self.router_d_h <= 0 or self.router_n_assoc < 0:
                raise ValueError("moe.router_d_h must be positive and router_n_assoc >= 0")
            if self.router == "hippocampal" and self.router_n_assoc <= 0:
                raise ValueError("moe.router='hippocampal' requires router_n_assoc > 0")
            if self.max_experts < len(self.initial_kinds):
                raise ValueError(
                    f"moe.max_experts ({self.max_experts}) < len(initial_kinds) "
                    f"({len(self.initial_kinds)})"
                )
            if self.max_new_params <= 0 or self.max_rounds <= 0:
                raise ValueError("moe.max_new_params and moe.max_rounds must be positive")
            if self.train_steps <= 0 or self.batch_size <= 0 or self.seq_len <= 0 or self.lr <= 0:
                raise ValueError("moe training budget fields must be positive")
            if self.warmup_steps < 0 or self.warmup_steps > self.train_steps:
                raise ValueError("moe.warmup_steps must be in [0, train_steps]")
            if not (0.0 <= self.min_lr_ratio <= 1.0):
                raise ValueError("moe.min_lr_ratio must be in [0, 1]")
            if self.router_steps <= 0 or self.router_lr <= 0:
                raise ValueError("moe.router_steps and moe.router_lr must be positive")
            if self.router_warmup_steps < 0 or self.router_warmup_steps > self.router_steps:
                raise ValueError("moe.router_warmup_steps must be in [0, router_steps]")
            if self.weight_decay < 0 or self.grad_clip < 0:
                raise ValueError("moe.weight_decay and moe.grad_clip must be >= 0")
            if self.balance_weight < 0:
                raise ValueError("moe.balance_weight must be >= 0")
            if self.eval_windows <= 0 or self.probe_batch_size <= 0 or self.probe_seq_len <= 0:
                raise ValueError("moe evaluation/probe sizes must be positive")
            if self.min_relative_improvement < 0:
                raise ValueError("moe.min_relative_improvement must be >= 0")


@dataclass
class UnifiedConfig:
    """Configuration for the Phase 6.1 unified plasticity stack.

    When `unified.enabled` is true the mutual-exclusion rules between the
    individual plastic subsystems are lifted and `UnifiedLM` composes whichever
    subsystems have their own `enabled` flag set (Phase 1 memory layers,
    Phase 2 hippocampus, Phase 3 fast weights + slow-weight consolidation,
    Phase 4 structural extras, Phase 5 MoE experts/router) in one model.

    Outside the unified stack the single-subsystem restrictions of Phases 1-5
    still apply exactly as before.
    """

    enabled: bool = False
    # Slow-weight consolidation target: "structural" (a shared Phase 4 residual
    # adapter) or "cortex" (the shared transformer cortex). Only used by the
    # Phase 6.1 learner; the model itself is agnostic.
    slow_pathway: str = "structural"

    def __post_init__(self) -> None:
        if self.enabled and self.slow_pathway not in ("structural", "cortex"):
            raise ValueError(
                "unified.slow_pathway must be 'structural' or 'cortex', "
                f"got {self.slow_pathway!r}"
            )


@dataclass
class DataConfig:
    source: str = "tinystories"  # also synthetic, episodic, sessions, multidomain or local_bytes
    # TinyStories: bytes of the official train file prefix to download and keep.
    subset_bytes: int = 32 * 1024 * 1024
    # Number of fixed validation windows used by the language-modeling benchmark.
    eval_windows: int = 64
    # Synthetic associative-recall task parameters.
    synthetic_keys: int = 16
    synthetic_pairs: int = 6
    synthetic_eval_samples: int = 4096
    # Episodic paired-associate task parameters (Phase 2).
    episodic_keys: int = 16
    episodic_values: int = 16
    episodic_pairs: int = 4          # experiences written per stream during training
    episodic_eval_streams: int = 512  # streams scored at each evaluation
    # Continual paired-associate sessions (Phase 3).
    continual_keys: int = 24
    continual_values: int = 16
    continual_sessions: int = 3
    continual_pairs: int = 8         # associations fixed per session
    continual_seed: int = 1234
    # Multi-domain synthetic task (Phase 5 MoE specialization/cooperation).
    multidomain_keys: int = 8
    multidomain_pairs: int = 3
    multidomain_domains: list[str] = field(
        default_factory=lambda: ["recall", "first", "repeat"]
    )
    multidomain_eval_samples: int = 512

    def __post_init__(self) -> None:
        if self.source not in ("tinystories", "synthetic", "episodic", "sessions", "multidomain", "local_bytes"):
            raise ValueError(f"unknown data.source: {self.source!r}")
        if self.subset_bytes <= 0 or self.eval_windows <= 0:
            raise ValueError("data.subset_bytes and data.eval_windows must be positive")
        if min(self.synthetic_keys, self.synthetic_pairs, self.synthetic_eval_samples) <= 0:
            raise ValueError("synthetic task parameters must be positive")
        if self.synthetic_pairs > self.synthetic_keys:
            raise ValueError("data.synthetic_pairs cannot exceed data.synthetic_keys")
        if self.episodic_keys <= 0 or self.episodic_values <= 0 or self.episodic_pairs <= 0:
            raise ValueError("episodic task parameters must be positive")
        if self.episodic_eval_streams <= 0:
            raise ValueError("data.episodic_eval_streams must be positive")
        if self.episodic_pairs > self.episodic_keys:
            raise ValueError("data.episodic_pairs cannot exceed data.episodic_keys")
        if (
            self.continual_keys <= 0
            or self.continual_values <= 0
            or self.continual_sessions <= 0
            or self.continual_pairs <= 0
        ):
            raise ValueError("continual session parameters must be positive")
        if self.continual_pairs > self.continual_keys:
            raise ValueError("data.continual_pairs cannot exceed data.continual_keys")
        if self.continual_sessions * self.continual_pairs > self.continual_keys:
            raise ValueError(
                "data.continual_sessions * data.continual_pairs cannot exceed data.continual_keys "
                "(sessions use disjoint keys)"
            )
        if self.multidomain_keys <= 0 or self.multidomain_pairs <= 0:
            raise ValueError("multidomain task parameters must be positive")
        if self.multidomain_pairs > self.multidomain_keys:
            raise ValueError("data.multidomain_pairs cannot exceed data.multidomain_keys")
        if self.multidomain_eval_samples <= 0:
            raise ValueError("data.multidomain_eval_samples must be positive")
        valid_domains = ("recall", "first", "repeat")
        if not self.multidomain_domains:
            raise ValueError("data.multidomain_domains must be non-empty")
        unknown_domains = [d for d in self.multidomain_domains if d not in valid_domains]
        if unknown_domains:
            raise ValueError(
                f"unknown data.multidomain_domains {unknown_domains}; allowed: {valid_domains}"
            )
        if len(set(self.multidomain_domains)) != len(self.multidomain_domains):
            raise ValueError("data.multidomain_domains must not contain duplicates")


@dataclass
class TrainConfig:
    # "full": all parameters trainable. "memory": cortex frozen, only Phase 1 memory layers train.
    # "hippocampus": cortex frozen, only the Phase 2 hippocampus trains.
    # "fast": cortex frozen, only Phase 3 fast-weight layers train.
    mode: str = "full"
    steps: int = 400
    batch_size: int = 32
    seq_len: int = 256
    lr: float = 3e-3
    warmup_steps: int = 40
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 100
    log_every: int = 20
    save_every: int = 100
    seed: int = 0
    device: str = "auto"  # "auto" | "cpu" | "mps" | "cuda"
    deterministic: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ("full", "memory", "hippocampus", "fast"):
            raise ValueError(f"unknown train.mode: {self.mode!r}")
        if self.steps <= 0 or self.batch_size <= 0 or self.seq_len <= 0:
            raise ValueError("train.steps, batch_size and seq_len must be positive")
        if self.lr <= 0:
            raise ValueError("train.lr must be positive")
        if self.device not in ("auto", "cpu", "mps", "cuda"):
            raise ValueError(f"unknown train.device: {self.device!r}")
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError("train.min_lr_ratio must be in [0, 1]")
        if self.warmup_steps < 0:
            raise ValueError("train.warmup_steps must be >= 0")
        if min(self.log_every, self.save_every, self.eval_every) <= 0:
            raise ValueError("train.log_every, save_every and eval_every must be positive")


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    hippocampus: HippocampusConfig = field(default_factory=HippocampusConfig)
    fast_weights: FastWeightsConfig = field(default_factory=FastWeightsConfig)
    structural: StructuralConfig = field(default_factory=StructuralConfig)
    moe: MoEConfig = field(default_factory=MoEConfig)
    unified: UnifiedConfig = field(default_factory=UnifiedConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    continual: ContinualConfig = field(default_factory=ContinualConfig)

    def validate(self) -> "Config":
        if self.train.seq_len > self.model.max_seq_len:
            raise ValueError(
                f"train.seq_len ({self.train.seq_len}) exceeds model.max_seq_len "
                f"({self.model.max_seq_len})"
            )
        if self.train.warmup_steps > self.train.steps:
            raise ValueError("train.warmup_steps cannot exceed train.steps")
        if self.memory.enabled:
            for d in self.memory.depths:
                if not (0 <= d < self.model.n_layers):
                    raise ValueError(
                        f"memory.depths entry {d} is out of range for n_layers={self.model.n_layers}"
                    )
        if self.train.mode == "memory":
            if not self.memory.enabled:
                raise ValueError("train.mode='memory' requires memory.enabled=true")
        if self.hippocampus.enabled:
            if self.memory.enabled and not self.unified.enabled:
                raise ValueError(
                    "memory.enabled and hippocampus.enabled cannot be combined in Phase 2 "
                    "(enable unified.enabled to compose subsystems in Phase 6.1)"
                )
            for d in self.hippocampus.tap_depths:
                if not (0 <= d < self.model.n_layers):
                    raise ValueError(
                        f"hippocampus.tap_depths entry {d} is out of range for "
                        f"n_layers={self.model.n_layers}"
                    )
        if self.train.mode == "hippocampus" and not self.hippocampus.enabled:
            raise ValueError("train.mode='hippocampus' requires hippocampus.enabled=true")
        if self.fast_weights.enabled:
            for d in self.fast_weights.depths:
                if not (-1 <= d < self.model.n_layers):
                    raise ValueError(
                        f"fast_weights.depths entry {d} is out of range for n_layers={self.model.n_layers} "
                        "(-1 = embeddings, 0..n_layers-1 = after block)"
                    )
            enabled_systems = sum(
                [self.memory.enabled, self.hippocampus.enabled, self.fast_weights.enabled]
            )
            if enabled_systems > 1 and not self.unified.enabled:
                raise ValueError(
                    "memory.enabled, hippocampus.enabled and fast_weights.enabled cannot be combined in Phase 3 "
                    "(enable unified.enabled to compose subsystems in Phase 6.1)"
                )
        if self.train.mode == "fast" and not self.fast_weights.enabled:
            raise ValueError("train.mode='fast' requires fast_weights.enabled=true")
        if self.structural.enabled:
            if (
                (self.memory.enabled or self.hippocampus.enabled or self.fast_weights.enabled)
                and not self.unified.enabled
            ):
                raise ValueError(
                    "structural.enabled cannot be combined with memory.enabled, "
                    "hippocampus.enabled or fast_weights.enabled in Phase 4 "
                    "(enable unified.enabled to compose subsystems in Phase 6.1)"
                )
            depths = (
                self.structural.candidate_depths
                if self.structural.candidate_depths is not None
                else list(range(-1, self.model.n_layers))
            )
            for d in depths:
                if not (-1 <= d < self.model.n_layers):
                    raise ValueError(
                        f"structural.candidate_depths entry {d} is out of range for "
                        f"n_layers={self.model.n_layers} (-1 = before block 0, "
                        "0..n_layers-1 = after block k)"
                    )
            if len(set(depths)) != len(depths):
                raise ValueError("structural.candidate_depths must not contain duplicates")
            if self.structural.seq_len > self.model.max_seq_len:
                raise ValueError(
                    f"structural.seq_len ({self.structural.seq_len}) exceeds model.max_seq_len "
                    f"({self.model.max_seq_len})"
                )
        if self.moe.enabled:
            if (
                (
                    self.memory.enabled
                    or self.hippocampus.enabled
                    or self.fast_weights.enabled
                    or self.structural.enabled
                )
                and not self.unified.enabled
            ):
                raise ValueError(
                    "moe.enabled cannot be combined with memory.enabled, hippocampus.enabled, "
                    "fast_weights.enabled or structural.enabled in Phase 5 "
                    "(enable unified.enabled to compose subsystems in Phase 6.1)"
                )
            for d in self.moe.depths:
                if not (-1 <= d < self.model.n_layers):
                    raise ValueError(
                        f"moe.depths entry {d} is out of range for n_layers={self.model.n_layers} "
                        "(-1 = before block 0 / on embeddings, 0..n_layers-1 = after base block k)"
                    )
            if self.moe.seq_len > self.model.max_seq_len:
                raise ValueError(
                    f"moe.seq_len ({self.moe.seq_len}) exceeds model.max_seq_len "
                    f"({self.model.max_seq_len})"
                )
        if self.data.source == "local_bytes" and (self.model.vocab_size != 256 or not self.moe.enabled):
            raise ValueError("local_bytes requires a byte vocabulary of 256 and an MoE model")
        if self.data.source == "synthetic":
            expected = 2 * self.data.synthetic_keys + 2
            if self.model.vocab_size != expected:
                raise ValueError(
                    f"synthetic vocab_size must be 2*synthetic_keys+2 = {expected}, "
                    f"got {self.model.vocab_size}"
                )
            needed = 2 * self.data.synthetic_pairs + 2
            if self.model.max_seq_len < needed:
                raise ValueError(
                    f"model.max_seq_len ({self.model.max_seq_len}) too small for synthetic "
                    f"sequence length {needed}"
                )
        if self.data.source == "episodic":
            if self.hippocampus.enabled and self.hippocampus.use_episodic:
                if self.data.episodic_pairs > self.hippocampus.n_slots:
                    raise ValueError(
                        f"data.episodic_pairs ({self.data.episodic_pairs}) exceeds episodic "
                        f"memory capacity hippocampus.n_slots ({self.hippocampus.n_slots})"
                    )
            expected = self.data.episodic_keys + self.data.episodic_values + 1
            if self.model.vocab_size != expected:
                raise ValueError(
                    f"episodic vocab_size must be episodic_keys+episodic_values+1 = {expected}, "
                    f"got {self.model.vocab_size}"
                )
            if self.model.max_seq_len < 2:
                raise ValueError("model.max_seq_len must be >= 2 for the episodic task")
            if self.train.seq_len != 2:
                raise ValueError("train.seq_len must be 2 for the episodic task")
        if self.data.source == "sessions":
            expected = self.data.continual_keys + self.data.continual_values + 1
            if self.model.vocab_size != expected:
                raise ValueError(
                    f"sessions vocab_size must be continual_keys+continual_values+1 = {expected}, "
                    f"got {self.model.vocab_size}"
                )
            if self.train.seq_len != 2:
                raise ValueError("train.seq_len must be 2 for the sessions task")
            if self.model.max_seq_len < 2:
                raise ValueError("model.max_seq_len must be >= 2 for the sessions task")
            if (
                self.data.continual_sessions * self.data.continual_pairs
                > self.data.continual_keys
            ):
                raise ValueError(
                    "data.continual_sessions * data.continual_pairs cannot exceed data.continual_keys"
                )
            if (self.hippocampus.enabled or self.memory.enabled) and not self.unified.enabled:
                raise ValueError(
                    "data.source='sessions' (Phase 3 consolidation) requires a plain cortex or "
                    "fast-weight cortex; memory/hippocampus systems are not combined with it"
                )
        if self.data.source == "multidomain":
            expected = 2 * self.data.multidomain_keys + 4
            if self.model.vocab_size != expected:
                raise ValueError(
                    f"multidomain vocab_size must be 2*multidomain_keys+4 = {expected}, "
                    f"got {self.model.vocab_size}"
                )
            needed = 2 * self.data.multidomain_pairs + 2
            if self.model.max_seq_len < needed:
                raise ValueError(
                    f"model.max_seq_len ({self.model.max_seq_len}) too small for multidomain "
                    f"sequence length {needed}"
                )
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        return _dataclass_from_dict(cls, data or {})

    def copy(self) -> "Config":
        return copy.deepcopy(self)


def _dataclass_from_dict(cls: type, data: dict[str, Any], path: str = ""):
    if not isinstance(data, dict):
        raise ValueError(f"expected a mapping at {path or cls.__name__}")
    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown config key(s) at {path or cls.__name__}: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        ftype = hints.get(f.name)
        if is_dataclass(ftype) and isinstance(value, dict):
            child_path = f"{path}.{f.name}" if path else f.name
            kwargs[f.name] = _dataclass_from_dict(ftype, value, child_path)
        else:
            kwargs[f.name] = value
    obj = cls(**kwargs)
    if is_dataclass(obj) and hasattr(obj, "__post_init__"):
        pass
    return obj


def load_config(path: str | Path) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return Config.from_dict(raw).validate()


def apply_overrides(cfg: Config, overrides: list[str] | None) -> Config:
    """Apply `section.key=value` overrides (values parsed as YAML scalars)."""
    if not overrides:
        return cfg
    data = cfg.to_dict()
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must look like key.path=value, got {item!r}")
        key, raw_value = item.split("=", 1)
        parts = key.strip().split(".")
        node = data
        for part in parts[:-1]:
            if not isinstance(node, dict) or part not in node:
                raise ValueError(f"unknown override path: {key!r}")
            node = node[part]
        if not isinstance(node, dict) or parts[-1] not in node:
            raise ValueError(f"unknown override path: {key!r}")
        node[parts[-1]] = yaml.safe_load(raw_value)
    return Config.from_dict(data).validate()

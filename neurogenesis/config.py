"""Typed, validated configuration for Neurogenesis (Phases 1-2)."""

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
class DataConfig:
    source: str = "tinystories"  # "tinystories" | "synthetic" | "episodic"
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

    def __post_init__(self) -> None:
        if self.source not in ("tinystories", "synthetic", "episodic"):
            raise ValueError(f"unknown data.source: {self.source!r}")
        if self.subset_bytes <= 0 or self.eval_windows <= 0:
            raise ValueError("data.subset_bytes and data.eval_windows must be positive")
        if self.synthetic_keys <= 0 or self.synthetic_pairs <= 0:
            raise ValueError("synthetic task parameters must be positive")
        if self.synthetic_pairs > self.synthetic_keys:
            raise ValueError("data.synthetic_pairs cannot exceed data.synthetic_keys")
        if self.episodic_keys <= 0 or self.episodic_values <= 0 or self.episodic_pairs <= 0:
            raise ValueError("episodic task parameters must be positive")
        if self.episodic_eval_streams <= 0:
            raise ValueError("data.episodic_eval_streams must be positive")
        if self.episodic_pairs > self.episodic_keys:
            raise ValueError("data.episodic_pairs cannot exceed data.episodic_keys")


@dataclass
class TrainConfig:
    # "full": all parameters trainable. "memory": cortex frozen, only Phase 1 memory layers train.
    # "hippocampus": cortex frozen, only the Phase 2 hippocampus trains.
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
        if self.mode not in ("full", "memory", "hippocampus"):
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


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    hippocampus: HippocampusConfig = field(default_factory=HippocampusConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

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
            if self.memory.enabled:
                raise ValueError(
                    "memory.enabled and hippocampus.enabled cannot be combined in Phase 2"
                )
            for d in self.hippocampus.tap_depths:
                if not (0 <= d < self.model.n_layers):
                    raise ValueError(
                        f"hippocampus.tap_depths entry {d} is out of range for "
                        f"n_layers={self.model.n_layers}"
                    )
        if self.train.mode == "hippocampus" and not self.hippocampus.enabled:
            raise ValueError("train.mode='hippocampus' requires hippocampus.enabled=true")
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

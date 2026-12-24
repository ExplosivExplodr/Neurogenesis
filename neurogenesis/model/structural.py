"""Expandable transformer layers and controlled module creation (Phase 4).

`ExpandableLM` wraps a standard `TransformerLM` cortex and keeps newly created
structural modules in a separate `extra` namespace. The forward order is given
by an explicit `stack` (base blocks and extra modules interleaved), so new
modules can be inserted at any base-layer boundary without renaming or touching
cortex parameters (`cortex.*` keys stay identical to the anchor).

Every module kind is identity-preserving at insertion:

- `transformer_layer`: a full `Block` whose attention output projection and MLP
  down projection are zero-initialised, so the block returns `h` exactly.
- `adapter`: a residual MLP `h + up(gelu(down(h)))` with zero-initialised `up`.
- `memory_layer`: the Phase 1 gated slot-memory layer with its gate at zero.

Modules receive only the hidden state (and RoPE tables for transformer layers),
so they compose with base blocks and with each other.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import (
    STRUCTURAL_MODULE_TYPES,
    MemoryConfig,
    ModelConfig,
    StructuralConfig,
)
from .idea_monotone_read import MonotoneSelfAttention
from .idea_successor import SuccessorRead
from .idea_transition import TransitionRead
from .memory import MemoryLayer
from .transformer import Block, TransformerLM


class ExpandableBlock(Block):
    """A transformer block whose residual contribution is exactly zero at init."""

    def __init__(
        self,
        cfg: ModelConfig,
        *,
        successor_read: bool = False,
        source_read: bool = False,
        monotone_read: bool = False,
    ) -> None:
        super().__init__(cfg)
        if monotone_read:
            self.attn = MonotoneSelfAttention(cfg)
        read_type = TransitionRead if source_read else SuccessorRead
        self.successor = read_type(cfg.d_model) if successor_read else None
        with torch.no_grad():
            self.attn.proj.weight.zero_()
            self.mlp.w_down.weight.zero_()

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        normalized = self.attn_norm(x)
        delta = self.attn(normalized, cos, sin)
        if self.successor is not None:
            delta = delta + self.successor(normalized)
        x = x + F.dropout(delta, p=self.dropout, training=self.training)
        x = x + self.mlp(self.ffn_norm(x))
        return x


class ResidualAdapter(nn.Module):
    """Bottleneck residual MLP adapter, identity at initialisation."""

    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        if hidden <= 0:
            raise ValueError("adapter hidden size must be positive")
        self.down = nn.Linear(d_model, hidden)
        self.up = nn.Linear(hidden, d_model)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.up(F.gelu(self.down(h)))


def make_structural_module(
    kind: str, model_cfg: ModelConfig, struct_cfg: StructuralConfig | None = None
) -> nn.Module:
    """Controlled module creation: build one allowed, identity-preserving module."""
    if kind not in STRUCTURAL_MODULE_TYPES:
        raise ValueError(f"unknown structural module type {kind!r}; allowed: {STRUCTURAL_MODULE_TYPES}")
    if kind == "transformer_layer":
        return ExpandableBlock(model_cfg)
    if kind == "adapter":
        hidden = struct_cfg.adapter_hidden if struct_cfg is not None else 128
        return ResidualAdapter(model_cfg.d_model, hidden)
    # memory_layer
    n_slots = struct_cfg.memory_n_slots if struct_cfg is not None else 32
    d_mem = struct_cfg.memory_d_mem if struct_cfg is not None else 64
    mem_cfg = MemoryConfig(enabled=True, depths=[0], n_slots=n_slots, d_mem=d_mem, gate_init=0.0)
    return MemoryLayer(model_cfg, mem_cfg)


def module_uses_rope(module: nn.Module) -> bool:
    return isinstance(module, (Block, ExpandableBlock))


def count_module_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


class ExpandableLM(nn.Module):
    """A `TransformerLM` cortex plus interleaved, expandable structural modules.

    State dict keys are `cortex.*` (identical to the anchor) and `extra.<id>.*`
    for created modules. `architecture()` captures the stack order and each
    extra module's kind; `from_architecture` rebuilds the same structure before
    loading weights.
    """

    def __init__(self, model_cfg: ModelConfig, struct_cfg: StructuralConfig | None = None) -> None:
        super().__init__()
        self.model_config = model_cfg
        self.structural_config = struct_cfg or StructuralConfig(enabled=True)
        self.cortex = TransformerLM(model_cfg)
        self.extra = nn.ModuleDict()
        self._kinds: dict[str, str] = {}
        self.stack: list[str] = [f"base:{i}" for i in range(model_cfg.n_layers)]
        self._module_counter = 0

    # -- architecture bookkeeping ------------------------------------------
    def next_module_id(self) -> str:
        while True:
            candidate = f"m{self._module_counter}"
            self._module_counter += 1
            if candidate not in self.extra:
                return candidate

    def architecture(self) -> dict:
        return {
            "stack": list(self.stack),
            "extras": {mid: {"kind": self._kinds[mid]} for mid in self.extra.keys()},
        }

    def _validate_architecture(self, arch: dict) -> None:
        if not isinstance(arch, dict) or "stack" not in arch or "extras" not in arch:
            raise ValueError("architecture must contain 'stack' and 'extras'")
        stack = list(arch["stack"])
        extras = dict(arch["extras"])
        if any(not isinstance(t, str) or not t.startswith(("base:", "extra:")) for t in stack):
            raise ValueError("architecture stack contains an unknown module reference")
        base_tokens = [t for t in stack if t.startswith("base:")]
        expected_base = [f"base:{i}" for i in range(self.model_config.n_layers)]
        if base_tokens != expected_base:
            raise ValueError(
                f"architecture stack must contain base layers in order {expected_base}, got {base_tokens}"
            )
        extra_tokens = [t for t in stack if t.startswith("extra:")]
        if not all(t.split(":", 1)[1] in extras for t in extra_tokens):
            raise ValueError("architecture stack references an extra module missing from 'extras'")
        if len(extra_tokens) != len(set(extra_tokens)):
            raise ValueError("architecture stack contains duplicate extra modules")
        for mid, spec in extras.items():
            kind = spec.get("kind") if isinstance(spec, dict) else None
            if kind not in STRUCTURAL_MODULE_TYPES:
                raise ValueError(f"architecture module {mid!r} has unknown kind {kind!r}")
            if f"extra:{mid}" not in extra_tokens:
                raise ValueError(f"architecture extra module {mid!r} is not in the stack")

    @classmethod
    def from_architecture(
        cls, model_cfg: ModelConfig, struct_cfg: StructuralConfig, arch: dict
    ) -> "ExpandableLM":
        model = cls(model_cfg, struct_cfg)
        model._validate_architecture(arch)
        stack = list(arch["stack"])
        extras = arch["extras"]
        for token in stack:
            if token.startswith("extra:"):
                mid = token.split(":", 1)[1]
                kind = extras[mid]["kind"]
                module = make_structural_module(kind, model_cfg, struct_cfg)
                model.extra[mid] = module
                model._kinds[mid] = kind
        model.stack = stack
        # Continue ids after the highest numeric restored id.
        nums = [int(m[1:]) for m in extras if m.startswith("m") and m[1:].isdigit()]
        model._module_counter = max(nums) + 1 if nums else 0
        return model

    # -- structural edits ---------------------------------------------------
    def insert_module(
        self, module_id: str, kind: str, module: nn.Module, after_base_depth: int
    ) -> int:
        """Insert `module` after base layer `after_base_depth` (-1 = after embeddings)."""
        if module_id in self.extra:
            raise ValueError(f"module id {module_id!r} already exists")
        if kind not in STRUCTURAL_MODULE_TYPES:
            raise ValueError(f"unknown structural module type {kind!r}")
        if after_base_depth == -1:
            index = 0
        else:
            base_token = f"base:{after_base_depth}"
            if base_token not in self.stack:
                raise ValueError(f"unknown base depth {after_base_depth} for stack {self.stack}")
            index = self.stack.index(base_token) + 1
        module.to(self.cortex.tok_emb.weight)
        module.train(self.training)
        self.extra[module_id] = module
        self._kinds[module_id] = kind
        self.stack.insert(index, f"extra:{module_id}")
        return index

    def remove_module(self, module_id: str) -> nn.Module:
        """Remove an extra module (rollback) and return it."""
        token = f"extra:{module_id}"
        if module_id not in self.extra or token not in self.stack:
            raise KeyError(f"no such extra module: {module_id!r}")
        module = self.extra[module_id]
        del self.extra[module_id]
        self._kinds.pop(module_id, None)
        self.stack.remove(token)
        return module

    def clear_extras(self) -> None:
        for mid in list(self.extra.keys()):
            self.remove_module(mid)

    # -- parameter views ----------------------------------------------------
    def cortex_parameters(self):
        return self.cortex.parameters()

    def extra_parameters(self, module_id: str | None = None):
        if module_id is None:
            return self.extra.parameters()
        return self.extra[module_id].parameters()

    def extra_stats(self) -> dict:
        by_id = {
            mid: {"kind": self._kinds[mid], "params": count_module_params(mod)}
            for mid, mod in self.extra.items()
        }
        return {
            "modules": by_id,
            "extra_params": sum(v["params"] for v in by_id.values()),
            "transformer_layers_added": sum(
                1 for v in by_id.values() if v["kind"] == "transformer_layer"
            ),
        }

    def load_cortex_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load anchor weights into the cortex with strict key/shape validation."""
        expected = self.cortex.state_dict()
        missing = set(expected) - set(state_dict)
        unexpected = set(state_dict) - set(expected)
        if missing or unexpected:
            raise ValueError(
                f"cortex state_dict key mismatch (missing={sorted(missing)}, "
                f"unexpected={sorted(unexpected)})"
            )
        for key, value in expected.items():
            if tuple(state_dict[key].shape) != tuple(value.shape):
                raise ValueError(
                    f"cortex state_dict shape mismatch for {key}: "
                    f"{tuple(state_dict[key].shape)} vs {tuple(value.shape)}"
                )
        self.cortex.load_state_dict(state_dict, strict=True)

    # -- forward ------------------------------------------------------------
    def _forward_extra(self, module: nn.Module, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        if module_uses_rope(module):
            return module(x, cos, sin)
        return module(x)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        cortex = self.cortex
        if idx.size(1) > self.model_config.max_seq_len:
            raise ValueError(
                f"sequence length {idx.size(1)} exceeds max_seq_len {self.model_config.max_seq_len}"
            )
        x = cortex.tok_emb(idx)
        for token in self.stack:
            if token.startswith("base:"):
                depth = int(token.split(":", 1)[1])
                x = cortex.blocks[depth](x, cortex.rope_cos, cortex.rope_sin)
            else:
                mid = token.split(":", 1)[1]
                x = self._forward_extra(self.extra[mid], x, cortex.rope_cos, cortex.rope_sin)
        x = cortex.norm(x)
        logits = cortex.lm_head(x)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

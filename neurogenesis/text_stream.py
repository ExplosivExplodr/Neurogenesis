"""Offline continual byte prediction on ordered UTF-8 documents.

The stream supplies its own next-byte targets. Raw text stays outside checkpoints.
Every update is tried on a disposable copy, evaluated on all exposed sources,
and compared to both reuse and no change. Only use trusted local checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
import torch.nn.functional as F

from .checkpoint import state_dict_digest
from .config import Config
from .data.lm import sample_lm_batch
from .eval import evaluate_language_model
from .model import MoELM
from .moe import expert_feasibility, load_moe_checkpoint, save_moe_checkpoint
from .proposer import Proposal
from .seeding import configure_determinism, set_seed

LENGTH = 32
LAYER = "d0"
KIND = "adapter"
ROUTING_MODES = ("joint", "gate-first")


@dataclass
class Document:
    digest: str
    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray


def documents(paths, *, seq_len: int = LENGTH):
    if not paths:
        raise ValueError("supply at least one UTF-8 document")
    if seq_len < 2:
        raise ValueError("seq_len must be at least 2")
    docs = []
    known = set()
    for path in paths:
        raw = Path(path).read_bytes()
        raw.decode("utf-8")  # reject binary inputs without normalizing bytes
        digest = hashlib.sha256(raw).hexdigest()
        if digest in known:
            raise ValueError("duplicate document in text stream")
        known.add(digest)
        size = len(raw) // 10
        if size < seq_len + 1:
            raise ValueError(f"each file needs at least {10 * (seq_len + 1)} bytes")
        tokens = np.frombuffer(raw, dtype=np.uint8)
        docs.append(Document(digest, tokens[:-2*size], tokens[-2*size:-size], tokens[-size:]))
    return docs


def configuration(seed, steps, experts, router, *, seq_len: int = LENGTH, d_model: int = 32):
    d_model = int(d_model)
    seq_len = int(seq_len)
    router_d_h = 16 if d_model == 32 else d_model
    return Config.from_dict({
        "model": dict(vocab_size=256, d_model=d_model, n_heads=4, n_layers=2,
                      d_ff=2 * d_model, max_seq_len=seq_len, dropout=0.0),
        "moe": dict(enabled=True, depths=[0], initial_kinds=[KIND], allowed_kinds=[KIND],
                    max_experts=experts, adapter_hidden=2 * d_model, router=router,
                    router_d_h=router_d_h, seq_len=seq_len, batch_size=8, seed=seed,
                    train_steps=steps, warmup_steps=0, router_steps=steps,
                    router_warmup_steps=0, router_lr=0.003, eval_windows=32),
        "train": dict(device="cpu", seed=seed, seq_len=seq_len, steps=steps,
                      batch_size=8, warmup_steps=0),
        "data": dict(source="local_bytes"),
    }).validate()


def measure(model, docs, split, cfg):
    seq_len = int(cfg.moe.seq_len)
    rows = []
    for doc in docs:
        tokens = getattr(doc, split)
        result = evaluate_language_model(
            model, tokens, np.ones_like(tokens), seq_len=seq_len, batch_size=8,
            n_windows=cfg.moe.eval_windows, device=torch.device("cpu"),
        )
        rows.append(result["bpb"])
    return rows


def replay_windows(docs, capacity, seed, *, seq_len: int = LENGTH):
    """Regenerate a bounded, balanced training cache without storing text on disk."""
    if not docs or not capacity:
        return None
    gen = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(docs), generator=gen).tolist()
    rows = []
    for i in range(capacity):
        source = docs[order[i % len(order)]].train
        x, y = sample_lm_batch(source, 1, seq_len, seed, i)
        rows.append(torch.cat((x, y[:, -1:]), dim=1))
    return torch.cat(rows)


def _fit_text_replay_head(model, cfg, source, replay, eid, seed):
    """Fit ONLY the new expert's replay gate (key + bias) to separate incoming stream vs replay."""
    seq_len = int(cfg.moe.seq_len)
    layer = model.moe[LAYER]
    router = layer.router
    if eid not in router.replay_heads:
        raise ValueError(f"expert {eid!r} is not a replay_head")
    model.eval()
    model.requires_grad_(False)
    key = router.expert_keys[eid]
    bias = router.expert_bias[eid]
    key.requires_grad_(True)
    bias.requires_grad_(True)
    with torch.no_grad():
        n_pos = max(1, len(replay) // cfg.moe.batch_size)
        pos_x = torch.cat(
            [sample_lm_batch(source, cfg.moe.batch_size, seq_len, seed + 50_000, i)[0] for i in range(n_pos)]
        )
        neg_x = replay[:, :-1]

        def extract(idx):
            x = model.cortex.tok_emb(idx)
            taps = {-1: x}
            x = model.cortex.blocks[0](x, model.cortex.rope_cos, model.cortex.rope_sin)
            taps[0] = x
            return router.replay_features(taps) * router.scale

        start = seq_len // 4
        pos_f = extract(pos_x)[:, start:].reshape(-1, router.d_h)
        neg_f = extract(neg_x)[:, start:].reshape(-1, router.d_h)

    opt = torch.optim.LBFGS([key, bias], max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(set_to_none=True)
        loss = (
            F.softplus(-(pos_f @ key + bias)).mean()
            + F.softplus(neg_f @ key + bias).mean()
        ) / 2.0 + 1e-4 * key.pow(2).mean()
        loss.backward()
        return loss

    opt.step(closure)
    key.requires_grad_(False)
    bias.requires_grad_(False)


def fit(model, cfg, source, replay, seed, eid=None, *, freeze_router: bool = False):
    seq_len = int(cfg.moe.seq_len)
    model.requires_grad_(False)
    if eid is None:
        network = model.cortex
        network.requires_grad_(True)
    else:
        network = model
        layer = model.moe[LAYER]
        layer.experts[eid].requires_grad_(True)
        if not freeze_router:
            layer.router.requires_grad_(True)
    network.train()
    params = [p for p in network.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.moe.lr, weight_decay=cfg.moe.weight_decay)
    gen = torch.Generator().manual_seed(seed)
    for step in range(cfg.moe.train_steps):
        count = cfg.moe.batch_size
        old = count // 2 if replay is not None else 0
        x, y = sample_lm_batch(source, count - old, seq_len, seed, step)
        if old:
            batch = replay[torch.randint(len(replay), (old,), generator=gen)]
            x = torch.cat((x, batch[:, :-1]))
            y = torch.cat((y, batch[:, 1:]))
        opt.zero_grad(set_to_none=True)
        _, loss = network(x, y)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.moe.grad_clip, error_if_nonfinite=True)
        opt.step()
    model.eval()


def passes(before, after, best, target, tolerance, min_gain):
    if not all(map(math.isfinite, after)):
        return "nonfinite"
    if after[target] >= before[target] * (1 - min_gain):
        return "target"
    for i, score in enumerate(after):
        if score > best[i] + tolerance:
            return f"regression:{i}"
    return "eligible" if fmean(after) < fmean(before) else "mean"


def candidate(model, cfg, target, seen, replay, seed, grow, *, routing_mode: str = "joint"):
    seq_len = int(cfg.moe.seq_len)
    new = MoELM.from_architecture(cfg.model, cfg.moe, model.architecture())
    new.load_state_dict(model.state_dict())
    new.eval()
    layer = new.moe[LAYER]
    sample, _ = sample_lm_batch(seen[target].train, 8, seq_len, seed, -1)
    gate_first = routing_mode == "gate-first" and cfg.moe.router == "hippocampal"
    with torch.no_grad():
        logits = new(sample)
        # Learned gates rank reuse candidates on a training-only probe.
        if grow:
            reason = expert_feasibility(new, cfg, Proposal(KIND, 0, 0.0, 0.0, {}))
            if reason:
                return None, reason
            use_replay_head = gate_first and replay is not None
            eid = new.add_expert(LAYER, KIND, replay_head=use_replay_head)
            if not torch.equal(logits, new(sample)):
                raise RuntimeError("growth changed predictions before training")
        else:
            eid = layer.expert_order[int(layer.last_gates.mean((0, 1)).argmax())]
    if grow and gate_first and replay is not None:
        _fit_text_replay_head(new, cfg, seen[target].train, replay, eid, seed)
        fit(new, cfg, seen[target].train, replay, seed, eid, freeze_router=True)
    else:
        freeze_router = gate_first and eid in layer.router.replay_heads
        fit(new, cfg, seen[target].train, replay, seed, eid, freeze_router=freeze_router)
    return new, eid


@torch.no_grad()
def specialization_report(model, docs, split, cfg, *, seed: int = 12345):
    """Measure unmarked per-document gate mass and forced-expert BPB matrix."""
    seq_len = int(cfg.moe.seq_len)
    model.eval()
    layer = model.moe[LAYER]
    order = layer.expert_order
    start = seq_len // 4
    domain_gates = []
    for i, doc in enumerate(docs):
        x, _ = sample_lm_batch(getattr(doc, split), 16, seq_len, seed + i, 0)
        model(x)
        means = layer.last_gates[:, start:].mean(dim=(0, 1)).tolist()
        domain_gates.append({eid: float(v) for eid, v in zip(order, means)})
    forced_bpb = {}
    for eid in order:
        model.set_routing_override({LAYER: eid})
        forced_bpb[eid] = measure(model, docs, split, cfg)
    model.clear_routing_override()
    return dict(expert_order=order, domain_gates=domain_gates, forced_bpb=forced_bpb)


def text_eval(model, meta, paths):
    cfg = Config.from_dict(meta["config"]).validate()
    docs = documents(paths, seq_len=int(cfg.moe.seq_len))
    state = meta["metrics"]
    if state["protocol"]["sources"] != [doc.digest for doc in docs]:
        raise ValueError("document contents or order differ from the checkpoint")
    values = measure(model.cpu(), docs[:meta["step"]], "test", cfg)
    return dict(bpb=values, mean_bpb=fmean(values))


def run(paths, out, *, cycles=None, seed=0, steps=32, experts=3, router="hippocampal",
        capacity=64, tolerance=0.02, resume=False, seq_len=LENGTH, d_model=32,
        routing_mode="joint"):
    if routing_mode not in ROUTING_MODES:
        raise ValueError(f"unknown routing_mode {routing_mode!r}; expected one of {ROUTING_MODES}")
    if routing_mode == "gate-first" and router != "hippocampal":
        raise ValueError("routing_mode='gate-first' requires router='hippocampal'")
    docs = documents(paths, seq_len=seq_len)
    horizon = len(docs) if cycles is None else cycles
    if (horizon < len(docs) or capacity < 0 or not 0 <= seed < 2**31
            or not math.isfinite(tolerance) or tolerance < 0):
        raise ValueError("invalid horizon, replay capacity, seed or tolerance")
    configure_determinism(True)
    set_seed(seed)
    cfg = configuration(seed, steps, experts, router, seq_len=seq_len, d_model=d_model)
    protocol = dict(version=1, sources=[d.digest for d in docs], capacity=capacity,
                    tolerance=tolerance, config=cfg.to_dict())
    if routing_mode != "joint":
        protocol["routing_mode"] = routing_mode
    out = Path(out)
    last = out / "last"
    if resume:
        model, meta = load_moe_checkpoint(last, cfg)
        state = meta["metrics"]
        if state["protocol"] != protocol:
            raise ValueError("incompatible text stream, settings or document order")
        history = state["history"]
        if (not history or len(history) != meta["step"] or len(history) > horizon
                or history[-1]["digest"] != state_dict_digest(model)
                or history[-1]["architecture"] != model.architecture()
                or state["cortex"] != state_dict_digest(model.cortex)):
            raise ValueError("checkpoint history or horizon mismatch")
    else:
        if last.exists() or (out / "results.json").exists():
            raise FileExistsError("use --resume or a fresh output directory")
        model = MoELM(cfg.model, cfg.moe)
        fit(model, cfg, docs[0].train, None, seed)
        state = dict(protocol=protocol, history=[], best=[], cortex=state_dict_digest(model.cortex))
    model.eval()
    history = state["history"]
    for index in range(len(history), horizon):
        cycle_seed = seed + index + 1
        set_seed(cycle_seed)
        seen = docs[:index+1]
        target = index % len(docs)
        before = measure(model, seen, "valid", cfg)
        best = [min(v, state["best"][i]) if i < len(state["best"]) else v
                for i, v in enumerate(before)]
        original = state_dict_digest(model)
        replay = replay_windows(
            [d for i, d in enumerate(seen) if i != target], capacity, cycle_seed, seq_len=seq_len
        )
        trials = []
        winner, action, score = model, "keep", fmean(before)
        for grow in (False, True):
            name = "grow" if grow else "reuse"
            if grow and len(model.moe[LAYER].experts) >= experts:
                continue
            if grow and routing_mode == "gate-first" and replay is None:
                continue
            trial, eid = candidate(
                model, cfg, target, seen, replay, cycle_seed, grow, routing_mode=routing_mode
            )
            if trial is None:
                trials.append(dict(action=name, decision=eid))
                continue
            values = measure(trial, seen, "valid", cfg)
            reason = passes(before, values, best, target, tolerance, cfg.moe.min_relative_improvement)
            trials.append(dict(action=name, expert=eid, decision=reason,
                               validation=None if reason == "nonfinite" else values))
            if reason == "eligible" and fmean(values) < score:
                winner, action, score = trial, name, fmean(values)
        if state_dict_digest(model) != original or state_dict_digest(winner.cortex) != state["cortex"]:
            raise RuntimeError("protected weights changed")
        model = winner
        validation = measure(model, seen, "valid", cfg)
        state["best"] = [min(a, b) for a, b in zip(best, validation)]
        row = dict(cycle=index+1, target=target, action=action, candidates=trials,
                   before=before, validation=validation, test=measure(model, seen, "test", cfg),
                   digest=state_dict_digest(model), architecture=model.architecture(),
                   parameters=model.parameter_report()["total"])
        history.append(row)
        save_moe_checkpoint(last, model, cfg, step=index+1, metrics=state)
        model, _ = load_moe_checkpoint(last, cfg)
        model.eval()
        if row["digest"] != state_dict_digest(model) or row["architecture"] != model.architecture():
            raise RuntimeError("text checkpoint round trip failed")
    final = history[-1]["test"]
    forgetting = [v - min(r["test"][i] for r in history[i:]) for i, v in enumerate(final)]
    spec = specialization_report(model, docs, "test", cfg, seed=seed + 90_000)
    report = dict(**state, mean_bpb=fmean(final), forgetting_bpb=forgetting, specialization=spec)
    tmp = out / "results.json.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(out / "results.json")
    return report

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


@dataclass
class Document:
    digest: str
    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray


def documents(paths):
    if not paths:
        raise ValueError("supply at least one UTF-8 document")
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
        if size < LENGTH + 1:
            raise ValueError(f"each file needs at least {10 * (LENGTH + 1)} bytes")
        tokens = np.frombuffer(raw, dtype=np.uint8)
        docs.append(Document(digest, tokens[:-2*size], tokens[-2*size:-size], tokens[-size:]))
    return docs


def configuration(seed, steps, experts, router):
    return Config.from_dict({
        "model": dict(vocab_size=256, d_model=32, n_heads=4, n_layers=2,
                      d_ff=64, max_seq_len=LENGTH, dropout=0.0),
        "moe": dict(enabled=True, depths=[0], initial_kinds=[KIND], allowed_kinds=[KIND],
                    max_experts=experts, adapter_hidden=64, router=router,
                    router_d_h=16, seq_len=LENGTH, batch_size=8, seed=seed,
                    train_steps=steps, warmup_steps=0, router_steps=steps,
                    router_warmup_steps=0, router_lr=0.003, eval_windows=32),
        "train": dict(device="cpu", seed=seed, seq_len=LENGTH, steps=steps,
                      batch_size=8, warmup_steps=0),
        "data": dict(source="local_bytes"),
    }).validate()


def measure(model, docs, split, cfg):
    rows = []
    for doc in docs:
        tokens = getattr(doc, split)
        result = evaluate_language_model(
            model, tokens, np.ones_like(tokens), seq_len=LENGTH, batch_size=8,
            n_windows=cfg.moe.eval_windows, device=torch.device("cpu"),
        )
        rows.append(result["bpb"])
    return rows


def replay_windows(docs, capacity, seed):
    """Regenerate a bounded, balanced training cache without storing text on disk."""
    if not docs or not capacity:
        return None
    gen = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(docs), generator=gen).tolist()
    rows = []
    for i in range(capacity):
        source = docs[order[i % len(order)]].train
        x, y = sample_lm_batch(source, 1, LENGTH, seed, i)
        rows.append(torch.cat((x, y[:, -1:]), dim=1))
    return torch.cat(rows)


def fit(model, cfg, source, replay, seed, eid=None):
    model.requires_grad_(False)
    if eid is None:
        network = model.cortex
        network.requires_grad_(True)
    else:
        network = model
        layer = model.moe[LAYER]
        layer.experts[eid].requires_grad_(True)
        layer.router.requires_grad_(True)
    network.train()
    params = [p for p in network.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.moe.lr, weight_decay=cfg.moe.weight_decay)
    gen = torch.Generator().manual_seed(seed)
    for step in range(cfg.moe.train_steps):
        count = cfg.moe.batch_size
        old = count // 2 if replay is not None else 0
        x, y = sample_lm_batch(source, count - old, LENGTH, seed, step)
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


def candidate(model, cfg, target, seen, replay, seed, grow):
    new = MoELM.from_architecture(cfg.model, cfg.moe, model.architecture())
    new.load_state_dict(model.state_dict())
    new.eval()
    layer = new.moe[LAYER]
    sample, _ = sample_lm_batch(seen[target].train, 8, LENGTH, seed, -1)
    with torch.no_grad():
        logits = new(sample)
        # Learned gates rank reuse candidates on a training-only probe.
        if grow:
            reason = expert_feasibility(new, cfg, Proposal(KIND, 0, 0.0, 0.0, {}))
            if reason:
                return None, reason
            eid = new.add_expert(LAYER, KIND)
            if not torch.equal(logits, new(sample)):
                raise RuntimeError("growth changed predictions before training")
        else:
            eid = layer.expert_order[int(layer.last_gates.mean((0, 1)).argmax())]
    fit(new, cfg, seen[target].train, replay, seed, eid)
    return new, eid


def text_eval(model, meta, paths):
    docs = documents(paths)
    state = meta["metrics"]
    if state["protocol"]["sources"] != [doc.digest for doc in docs]:
        raise ValueError("document contents or order differ from the checkpoint")
    cfg = Config.from_dict(meta["config"]).validate()
    values = measure(model.cpu(), docs[:meta["step"]], "test", cfg)
    return dict(bpb=values, mean_bpb=fmean(values))


def run(paths, out, *, cycles=None, seed=0, steps=32, experts=3, router="hippocampal",
        capacity=64, tolerance=0.02, resume=False):
    docs = documents(paths)
    horizon = len(docs) if cycles is None else cycles
    if (horizon < len(docs) or capacity < 0 or not 0 <= seed < 2**31
            or not math.isfinite(tolerance) or tolerance < 0):
        raise ValueError("invalid horizon, replay capacity, seed or tolerance")
    configure_determinism(True)
    set_seed(seed)
    cfg = configuration(seed, steps, experts, router)
    protocol = dict(version=1, sources=[d.digest for d in docs], capacity=capacity,
                    tolerance=tolerance, config=cfg.to_dict())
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
        replay = replay_windows([d for i, d in enumerate(seen) if i != target], capacity, cycle_seed)
        trials = []
        winner, action, score = model, "keep", fmean(before)
        for grow in (False, True):
            name = "grow" if grow else "reuse"
            if grow and len(model.moe[LAYER].experts) >= experts:
                continue
            trial, eid = candidate(model, cfg, target, seen, replay, cycle_seed, grow)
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
    report = dict(**state, mean_bpb=fmean(final), forgetting_bpb=forgetting)
    tmp = out / "results.json.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(out / "results.json")
    return report

"""Reproducible TinyStories preparation: pinned download, fingerprint, tokenizer, token files.

Inputs:
- TinyStoriesV2-GPT4-train.txt prefix (`subset_bytes` bytes, truncated back to the
  last complete `<|endoftext|>` document boundary),
- the complete TinyStoriesV2-GPT4-valid.txt.

The Hugging Face revision (commit sha) is resolved and recorded so the same
prepared dataset can be rebuilt or verified later. All derived files carry
sha256 checksums in meta.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .. import DATA_FORMAT_VERSION
from ..config import Config
from ..paths import artifacts_dir, prepared_dir

HF_DATASET = "roneneldan/TinyStories"
HF_API = f"https://huggingface.co/api/datasets/{HF_DATASET}/revision/main"
HF_BASE = f"https://huggingface.co/datasets/{HF_DATASET}/resolve"
TRAIN_FILE = "TinyStoriesV2-GPT4-train.txt"
VALID_FILE = "TinyStoriesV2-GPT4-valid.txt"
EOS_TEXT = "<|endoftext|>"
EOS_BYTES = EOS_TEXT.encode("utf-8")
USER_AGENT = "neurogenesis-phase1/0.1 (+research)"

META_FILE = "meta.json"
TOKENIZER_FILE = "tokenizer.json"
TRAIN_TOKENS = "train.bin"
VALID_TOKENS = "valid.bin"
TRAIN_TOKEN_BYTES = "train.token_bytes.bin"
VALID_TOKEN_BYTES = "valid.token_bytes.bin"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 / ByteLevel byte-to-unicode table."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def resolve_revision(timeout: float = 30.0) -> str:
    """Resolve the current commit sha of the dataset `main` revision."""
    req = urllib.request.Request(HF_API, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        sha = payload.get("sha")
        if isinstance(sha, str) and len(sha) == 40:
            return sha
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        print(f"[prepare] warning: could not resolve Hugging Face revision ({exc}); using 'main'")
    return "main"


def _download(url: str, dest: Path, max_bytes: int | None = None, retries: int = 3) -> int:
    """Stream a URL to `dest` atomically. If max_bytes is set, request only that prefix."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + f".part-{uuid.uuid4().hex[:8]}")
    headers = {"User-Agent": USER_AGENT}
    if max_bytes is not None:
        headers["Range"] = f"bytes=0-{max_bytes - 1}"
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            written = 0
            with urllib.request.urlopen(req, timeout=120) as resp:
                status = getattr(resp, "status", 200)
                if max_bytes is not None and status == 200:
                    print("[prepare] warning: server ignored Range; reading prefix from full stream")
                with open(part, "wb") as f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        if max_bytes is not None and written + len(chunk) > max_bytes:
                            chunk = chunk[: max_bytes - written]
                        f.write(chunk)
                        written += len(chunk)
                        if max_bytes is not None and written >= max_bytes:
                            break
                    f.flush()
                    os.fsync(f.fileno())
            if written == 0:
                raise IOError("empty response")
            os.replace(part, dest)
            return written
        except Exception as exc:  # noqa: BLE001 - retried below
            last_exc = exc
            try:
                if part.exists():
                    part.unlink()
            except OSError:
                pass
            if attempt < retries:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"failed to download {url}: {last_exc}")


def split_documents(text: str) -> list[str]:
    docs = []
    for piece in text.split(EOS_TEXT):
        piece = piece.strip()
        if piece:
            docs.append(piece)
    return docs


def train_tokenizer(docs: list[str], vocab_size: int) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=[EOS_TEXT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(docs, trainer=trainer, length=len(docs))
    return tok


def token_byte_lengths(tokenizer: Tokenizer, vocab_size: int, eos_id: int) -> np.ndarray:
    """Number of UTF-8 text bytes each token id represents (EOS marker counts as 0)."""
    inverse = {ch: b for b, ch in bytes_to_unicode().items()}
    lengths = np.zeros(vocab_size, dtype=np.uint8)
    for tid in range(vocab_size):
        if tid == eos_id:
            lengths[tid] = 0
            continue
        piece = tokenizer.id_to_token(tid)
        count = 0
        for ch in piece:
            if ch not in inverse:
                raise ValueError(f"token {tid} ({piece!r}) contains non-ByteLevel character {ch!r}")
            count += 1
        if count > 255:
            raise ValueError(f"token {tid} longer than 255 bytes")
        lengths[tid] = count
    return lengths


def encode_documents(tokenizer: Tokenizer, docs: list[str], eos_id: int) -> np.ndarray:
    """Encode documents, separating each by an EOS token id; returns uint16 array."""
    encodings = tokenizer.encode_batch(docs)
    chunks: list[np.ndarray] = []
    eos = np.array([eos_id], dtype=np.uint16)
    for enc in encodings:
        chunks.append(np.asarray(enc.ids, dtype=np.uint16))
        chunks.append(eos)
    if not chunks:
        return np.zeros(0, dtype=np.uint16)
    return np.concatenate(chunks)


def _save_array_atomic(path: Path, array: np.ndarray) -> None:
    tmp = path.with_name(path.name + f".tmp-{uuid.uuid4().hex[:8]}")
    with open(tmp, "wb") as f:
        f.write(array.tobytes())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _write_json_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + f".tmp-{uuid.uuid4().hex[:8]}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def compute_fingerprint(meta: dict) -> str:
    core = {
        "source": meta["source"],
        "revision": meta["revision"],
        "tokenizer_sha256": meta["tokenizer"]["sha256"],
        "eos_id": meta["tokenizer"]["eos_id"],
        "vocab_size": meta["tokenizer"]["vocab_size"],
        "train": {k: meta["train"][k] for k in ("raw_sha256", "sha256", "tokens", "bytes")},
        "valid": {k: meta["valid"][k] for k in ("raw_sha256", "sha256", "tokens", "bytes")},
    }
    blob = json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def prepare_tinystories(
    cfg: Config,
    root: str | Path | None = None,
    *,
    force: bool = False,
    log=print,
) -> dict:
    """Prepare (or reuse) the tokenised TinyStories dataset. Returns the meta dict."""
    vocab_size = cfg.model.vocab_size
    subset_bytes = cfg.data.subset_bytes
    out_dir = prepared_dir(cfg, root)
    meta_path = out_dir / META_FILE
    config_key = {"subset_bytes": int(subset_bytes), "vocab_size": int(vocab_size)}

    if meta_path.is_file() and not force:
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if existing.get("config") == config_key and existing.get("format_version") == DATA_FORMAT_VERSION:
                needed = [TOKENIZER_FILE, TRAIN_TOKENS, VALID_TOKENS, TRAIN_TOKEN_BYTES, VALID_TOKEN_BYTES]
                if all((out_dir / name).is_file() for name in needed):
                    log(f"[prepare] reusing prepared data at {out_dir} (fingerprint {existing['fingerprint'][:12]})")
                    return existing
        except (OSError, ValueError, KeyError):
            pass

    raw_dir = artifacts_dir(root) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    revision = resolve_revision()
    base = f"{HF_BASE}/{revision}"

    train_raw = raw_dir / f"tinystories_v2_train_prefix_{subset_bytes}.txt"
    valid_raw = raw_dir / "tinystories_v2_valid.txt"
    if force or not train_raw.is_file():
        log(f"[prepare] downloading first {subset_bytes / 1e6:.1f} MB of {TRAIN_FILE} @ {revision[:12]}")
        got = _download(f"{base}/{TRAIN_FILE}", train_raw, max_bytes=subset_bytes)
        log(f"[prepare] downloaded {got / 1e6:.1f} MB -> {train_raw.name}")
    if force or not valid_raw.is_file():
        log(f"[prepare] downloading {VALID_FILE} @ {revision[:12]}")
        got = _download(f"{base}/{VALID_FILE}", valid_raw)
        log(f"[prepare] downloaded {got / 1e6:.1f} MB -> {valid_raw.name}")

    # Train prefix: keep only complete documents (cut at the last EOS marker).
    raw_train = train_raw.read_bytes()
    cut = raw_train.rfind(EOS_BYTES)
    if cut < 0:
        raise ValueError("train prefix contains no complete document boundary")
    train_text = raw_train[: cut + len(EOS_BYTES)].decode("utf-8")
    valid_text = valid_raw.read_bytes().decode("utf-8")
    train_docs = split_documents(train_text)
    valid_docs = split_documents(valid_text)
    log(f"[prepare] documents: train={len(train_docs)}, valid={len(valid_docs)}")

    log(f"[prepare] training byte-level BPE tokenizer (vocab_size={vocab_size})")
    tokenizer = train_tokenizer(train_docs, vocab_size)
    actual_vocab = tokenizer.get_vocab_size()
    if actual_vocab > vocab_size:
        raise ValueError(f"tokenizer vocab {actual_vocab} exceeds requested {vocab_size}")
    eos_id = tokenizer.token_to_id(EOS_TEXT)
    if eos_id is None:
        raise ValueError("tokenizer has no EOS token")
    byte_lengths = token_byte_lengths(tokenizer, actual_vocab, eos_id)

    train_ids = encode_documents(tokenizer, train_docs, eos_id)
    valid_ids = encode_documents(tokenizer, valid_docs, eos_id)
    if int(train_ids.max()) >= 65535 or int(valid_ids.max()) >= 65535:
        raise ValueError("token ids do not fit in uint16")
    train_len = byte_lengths[train_ids]
    valid_len = byte_lengths[valid_ids]
    expected_train_bytes = sum(len(d.encode("utf-8")) for d in train_docs)
    expected_valid_bytes = sum(len(d.encode("utf-8")) for d in valid_docs)
    if int(train_len.sum()) != expected_train_bytes or int(valid_len.sum()) != expected_valid_bytes:
        raise AssertionError(
            "token byte accounting mismatch: "
            f"train {int(train_len.sum())} vs {expected_train_bytes}, "
            f"valid {int(valid_len.sum())} vs {expected_valid_bytes}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / TOKENIZER_FILE
    tokenizer.save(str(tok_path))
    _save_array_atomic(out_dir / TRAIN_TOKENS, train_ids)
    _save_array_atomic(out_dir / VALID_TOKENS, valid_ids)
    _save_array_atomic(out_dir / TRAIN_TOKEN_BYTES, train_len)
    _save_array_atomic(out_dir / VALID_TOKEN_BYTES, valid_len)

    meta = {
        "format_version": DATA_FORMAT_VERSION,
        "source": "tinystories_v2_gpt4",
        "config": config_key,
        "revision": revision,
        "urls": {"train": f"{base}/{TRAIN_FILE}", "valid": f"{base}/{VALID_FILE}"},
        "tokenizer": {
            "type": "byte_level_bpe",
            "requested_vocab_size": int(vocab_size),
            "vocab_size": int(actual_vocab),
            "eos_id": int(eos_id),
            "sha256": sha256_file(tok_path),
        },
        "train": {
            "range_bytes": int(subset_bytes),
            "raw_sha256": sha256_file(train_raw),
            "documents": len(train_docs),
            "tokens": int(train_ids.size),
            "bytes": int(train_len.sum()),
            "sha256": sha256_file(out_dir / TRAIN_TOKENS),
            "token_bytes_sha256": sha256_file(out_dir / TRAIN_TOKEN_BYTES),
        },
        "valid": {
            "documents": len(valid_docs),
            "tokens": int(valid_ids.size),
            "bytes": int(valid_len.sum()),
            "sha256": sha256_file(out_dir / VALID_TOKENS),
            "token_bytes_sha256": sha256_file(out_dir / VALID_TOKEN_BYTES),
            "raw_sha256": sha256_file(valid_raw),
        },
    }
    meta["fingerprint"] = compute_fingerprint(meta)
    _write_json_atomic(meta_path, meta)
    log(f"[prepare] wrote {out_dir} (fingerprint {meta['fingerprint'][:12]})")
    return meta

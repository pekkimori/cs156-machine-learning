"""Pool every MiniLM window from the synopsis and public training-review sources."""

import hashlib
import sqlite3
from contextlib import closing
from itertools import chain, islice

import numpy as np
from sklearn.preprocessing import normalize

from .data import DEFAULT_DATASET

MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MINILM_DIMENSIONS = 384


def load_minilm():
    """Load a frozen, pinned encoder once per run that needs new embeddings."""
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    return SentenceTransformer(MINILM_MODEL, revision=MINILM_REVISION).eval()


def encode_windows(model, documents):
    """Pool contextual windows by their non-special token counts."""
    import torch

    tokenizer = model.tokenizer
    window = model.max_seq_length - tokenizer.num_special_tokens_to_add(pair=False)
    pooled = np.zeros((len(documents), MINILM_DIMENSIONS), dtype=np.float32)

    def windows():
        for row, document in enumerate(documents):
            tokens = tokenizer.encode(document, add_special_tokens=False, truncation=False, verbose=False)
            for start in range(0, len(tokens), window):
                chunk = tokens[start:start + window]
                yield row, len(chunk), [tokenizer.cls_token_id, *chunk, tokenizer.sep_token_id]

    chunks = windows()
    with torch.inference_mode():
        while batch := list(islice(chunks, 64)):
            rows, lengths, tokens = zip(*batch)
            inputs = tokenizer.pad({"input_ids": list(tokens)}, padding=True, return_tensors="pt")
            features = {key: value.to(model.device) for key, value in inputs.items()}
            vectors = model(features)["sentence_embedding"].float().cpu().numpy()
            np.add.at(pooled, list(rows), vectors * np.asarray(lengths, dtype=np.float32)[:, None])
    return normalize(pooled, copy=False)


def full_text_vectors(synopses, reviews):
    """Embed full source text and give each available source equal weight per title."""
    cache_key = hashlib.sha256(f"{MINILM_MODEL}/{MINILM_REVISION}/token-pool-v1".encode()).hexdigest()[:16]
    cache = DEFAULT_DATASET.parent / f"minilm-full-text-{cache_key}.sqlite3"
    cache.parent.mkdir(parents=True, exist_ok=True)
    documents = list(chain(synopses, reviews))
    embeddings = np.zeros((len(documents), MINILM_DIMENSIONS), dtype=np.float32)
    model = None
    with closing(sqlite3.connect(cache, timeout=60)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS embeddings (digest BLOB PRIMARY KEY, vector BLOB NOT NULL)")
        pending = {}
        pending_size = 0

        def flush():
            nonlocal model
            if model is None:
                model = load_minilm()
            vectors = encode_windows(model, [document for document, _ in pending.values()])
            for (_, rows), vector in zip(pending.values(), vectors):
                embeddings[rows] = vector
            # Commit each batch so another run can reuse work after an interruption.
            with db:
                db.executemany("INSERT OR IGNORE INTO embeddings VALUES (?, ?)",
                               ((key, vector.tobytes()) for key, vector in zip(pending, vectors)))
            pending.clear()

        for row, document in enumerate(documents):
            if not document:
                continue
            key = hashlib.sha256(document.encode()).digest()
            cached = db.execute("SELECT vector FROM embeddings WHERE digest = ?", (key,)).fetchone()
            if cached is not None:
                embeddings[row] = np.frombuffer(cached[0], dtype=np.float32)
            elif key in pending:
                pending[key][1].append(row)
            else:
                pending[key] = (document, [row])
                pending_size += len(document)
                if pending_size >= 500_000:
                    flush()
                    pending_size = 0
        if pending:
            flush()

    synopsis_vectors, review_vectors = np.split(embeddings, [len(synopses)])
    return normalize(synopsis_vectors + review_vectors)

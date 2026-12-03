"""Catalog features and cached MiniLM embeddings for the controlled comparisons."""

import ast
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer

MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def genre_tags(value):
    try:
        values = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return []
    if not isinstance(values, list):
        return []
    return [genre.strip().casefold() for genre in values if isinstance(genre, str) and genre.strip()]


def metadata_features(catalog):
    """Port the Assignment 1 metadata model to fields in the public catalog."""
    empty = pd.Series("", index=catalog.index, dtype=str)
    genre_rows = catalog.get("genre", empty).map(genre_tags)
    genre_indicators = MultiLabelBinarizer().fit_transform(genre_rows)
    year = pd.to_numeric(
        catalog.get("aired", empty).str.split(" to ", n=1).str[0].str.extract(
            r"\b((?:19|20)\d{2})\b", expand=False,
        ),
        errors="coerce",
    )
    episodes = pd.to_numeric(catalog.get("episodes", empty), errors="coerce")
    numeric = pd.DataFrame({"year": year, "log episodes": np.log1p(episodes.where(episodes > 0))})
    available = numeric.notna().any(axis=1).to_numpy() | genre_rows.map(bool).to_numpy()
    numeric = numeric.fillna(numeric.median())
    standardized = (numeric - numeric.mean()).div(numeric.std(ddof=0).replace(0, 1)).fillna(0)
    return np.column_stack((genre_indicators, standardized)), available


def embed_synopses(texts, cache_dir):
    """Encode the supplied text with frozen MiniLM weights and cache by input content."""
    key_data = json.dumps([MINILM_MODEL, MINILM_REVISION, texts], ensure_ascii=False).encode()
    cache = Path(cache_dir) / f"synopsis-minilm-{hashlib.sha256(key_data).hexdigest()[:20]}.npy"
    if cache.is_file():
        return np.load(cache, allow_pickle=False)

    import torch
    from sentence_transformers import SentenceTransformer

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    print(f"Encoding {len(texts):,} synopsis passages with MiniLM on {device}.", flush=True)
    model = SentenceTransformer(MINILM_MODEL, revision=MINILM_REVISION, device=device)
    model.eval()
    vectors = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            np.save(stream, vectors, allow_pickle=False)
            stream.flush()
            pending.replace(cache)
        finally:
            pending.unlink(missing_ok=True)
    return vectors

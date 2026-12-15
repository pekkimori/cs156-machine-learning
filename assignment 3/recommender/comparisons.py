"""Compare the personalized ranker with simpler features and peer matching."""

import ast
import hashlib
import json
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import MultiLabelBinarizer, normalize

from .data import DEFAULT_DATASET
from .evaluation import (
    REVIEW_GRID, best_config, evaluate_viewers, paired_intervals, scoring_cases, tie_averaged_ndcg,
    tune,
)
from .features import SEED, TextSpace, build_title_features, standardize, synopsis_prose, text_features
from .ranking import Ranker, fit_title_preferences

METADATA = "Catalog metadata ridge"
PERSONALIZED = "Personalized ranker"
LEXICAL = "Synopsis TF-IDF/SVD ridge"
MINILM = "Synopsis MiniLM ridge"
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
    empty = pd.Series("", index=catalog.index)
    genres = catalog.get("genre", empty).map(genre_tags)
    indicators = MultiLabelBinarizer().fit_transform(genres)
    year = pd.to_numeric(catalog.get("aired", empty).str.split(" to ", n=1).str[0].str.extract(
        r"\b((?:19|20)\d{2})\b", expand=False,
    ), errors="coerce")
    episodes = pd.to_numeric(catalog.get("episodes", empty), errors="coerce")
    numeric = pd.DataFrame({"year": year, "log episodes": np.log1p(episodes.where(episodes > 0))})
    available = numeric.notna().any(axis=1).to_numpy() | genres.map(bool).to_numpy()
    return np.column_stack((indicators, standardize(numeric.fillna(numeric.median())))), available


def embed_synopses(passages):
    """Cache the frozen encoder's output for the exact input passages."""
    key = json.dumps([MINILM_MODEL, MINILM_REVISION, passages], ensure_ascii=False).encode()
    cache = DEFAULT_DATASET.parent / f"synopsis-minilm-{hashlib.sha256(key).hexdigest()[:20]}.npy"
    if cache.is_file():
        return np.load(cache, allow_pickle=False)

    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = SentenceTransformer(MINILM_MODEL, revision=MINILM_REVISION)
    model.eval()
    embeddings = model.encode(passages, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            np.save(stream, embeddings, allow_pickle=False)
            stream.flush()
            pending.replace(cache)
        finally:
            pending.unlink(missing_ok=True)
    return embeddings


def compare_ridge_features(matrix, available, column_for, validation, test):
    def predictors(cases):
        return [
            partial(fit_title_preferences, matrix, available, column_for, case.visible, case.candidates)
            for case in cases
        ]

    def scores(predict, config):
        # Unsupported titles share a bottom rank; an unfitted viewer ties all titles.
        values, supported, _ = predict(config)
        return np.where(supported, values, -np.inf)

    validation_predictors = predictors(validation)
    config = best_config(
        REVIEW_GRID, [partial(scores, predict) for predict in validation_predictors], validation,
    )
    return tuple(
        pd.Series([tie_averaged_ndcg(scores(predict, config), case.relevance)
                   for predict, case in zip(predictions, cases)])
        for predictions, cases in [(validation_predictors, validation), (predictors(test), test)]
    )


def compare_encoders(catalog, column_for, validation, test):
    passages = [" ".join(synopsis_prose(text).split()[:64]) for text in catalog["synopsis"]]
    lexical = TextSpace(passages)
    rows = np.flatnonzero(lexical.available)
    dimensions = lexical.coordinates.shape[1]
    if not dimensions:
        return None
    embeddings = embed_synopses([passages[row] for row in rows])
    projected = normalize(TruncatedSVD(n_components=dimensions, random_state=SEED)
                          .fit_transform(embeddings))
    contextual = np.zeros_like(lexical.coordinates)
    contextual[rows] = projected - projected.mean(axis=0)

    metrics, scores = {}, {}
    for name, matrix in [(LEXICAL, text_features(lexical)), (MINILM, contextual)]:
        validation_scores, scores[name] = compare_ridge_features(
            matrix, lexical.available, column_for, validation, test,
        )
        metrics[name] = {"Validation NDCG@10": validation_scores.mean(),
                         "Public test NDCG@10": scores[name].mean()}
    difference = scores[MINILM] - scores[LEXICAL]
    return {"metrics": metrics, "matched_titles": len(rows), "dimensions": dimensions,
            "paired_difference": paired_intervals(difference.to_frame("Encoder"))["Encoder"]}


def evaluate_comparisons(ranker, settings, catalog, experiment, community, full_test, full_coverage):
    """Score alternatives on the same visible histories and hidden titles as the full model."""
    column_for = ranker.titles.column_for
    validation = list(scoring_cases(experiment.validation, ranker.titles))
    test = list(scoring_cases(experiment.test, ranker.titles))
    metadata_validation, metadata_test = compare_ridge_features(
        *metadata_features(catalog), column_for, validation, test,
    )

    synopsis_titles = build_title_features(catalog, experiment.training_reviews, review_text=False)
    synopsis_ranker = Ranker(synopsis_titles, experiment.training_histories)
    synopsis_settings = tune(synopsis_ranker, experiment.validation)
    ablations = {}
    for label, model, config, taste_matches, signal in [
        ("Add text-based peer matches", ranker, settings, False, 2),
        ("Add review prose", synopsis_ranker, synopsis_settings, True, 1),
    ]:
        variant_validation, _, _ = evaluate_viewers(
            model, config, experiment.validation, community, taste_matches=taste_matches,
        )
        variant_test, variant_coverage, _ = evaluate_viewers(
            model, config, experiment.test, community, taste_matches=taste_matches,
        )
        difference = full_test[PERSONALIZED] - variant_test[PERSONALIZED]
        ablations[label] = {
            "variant_validation": variant_validation[PERSONALIZED].mean(),
            "variant_test": variant_test[PERSONALIZED].mean(),
            "coverage_before": variant_coverage[signal],
            "coverage_after": full_coverage[signal],
            **paired_intervals(difference.to_frame(label))[label],
        }
    encoders = compare_encoders(catalog, column_for, validation, test)
    return metadata_validation.mean(), metadata_test, ablations, encoders

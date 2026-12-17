"""Compare the personalized ranker with simpler features and peer matching."""

import ast
from functools import partial

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import MultiLabelBinarizer, normalize

from .evaluation import (
    REVIEW_GRID, best_config, evaluate_viewers, paired_intervals, scoring_cases, tie_averaged_ndcg,
    tune,
)
from .features import SEED, build_title_features, standardize
from .ranking import Ranker, fit_title_preferences

METADATA = "Catalog metadata ridge"
PERSONALIZED = "Personalized ranker"
LEXICAL = "Full-text TF-IDF/SVD ridge"
MINILM = "Full-text MiniLM ridge"
LDA = "Full-text LDA ridge"


def genre_tags(value):
    """Parse the snapshot's genre list and normalize its labels for encoding."""
    try:
        values = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return []
    if not isinstance(values, list):
        return []
    return [genre.strip().casefold() for genre in values if isinstance(genre, str) and genre.strip()]


def metadata_features(catalog):
    """Build catalog-aligned features for the metadata-only ridge baseline."""
    empty = pd.Series("", index=catalog.index)
    genres = catalog.get("genre", empty).map(genre_tags)
    indicators = MultiLabelBinarizer().fit_transform(genres)
    # Take the first year of an airing range and use log episode counts to reduce
    # the influence of unusually long series.
    year = pd.to_numeric(catalog.get("aired", empty).str.split(" to ", n=1).str[0].str.extract(
        r"\b((?:19|20)\d{2})\b", expand=False,
    ), errors="coerce")
    episodes = pd.to_numeric(catalog.get("episodes", empty), errors="coerce")
    numeric = pd.DataFrame({"year": year, "log episodes": np.log1p(episodes.where(episodes > 0))})
    # Capture genuine metadata availability before median imputation fills gaps.
    available = numeric.notna().any(axis=1).to_numpy() | genres.map(bool).to_numpy()
    return np.column_stack((indicators, standardize(numeric.fillna(numeric.median())))), available


def compare_ridge_features(matrix, available, column_for, validation, test):
    """Tune the ridge fit on validation and score both splits with that setting."""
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


def compare_encoders(lexical, embeddings, topic_mixtures, column_for, validation, test):
    """Compare the full-text encoders on shared titles and equal feature widths."""
    matched = lexical.available & np.any(embeddings, axis=1)
    if topic_mixtures is not None:
        matched &= np.any(topic_mixtures, axis=1)
    rows = np.flatnonzero(matched)
    widths = [lexical.coordinates.shape[1], embeddings.shape[1], len(rows) - 1]
    if topic_mixtures is not None:
        widths.append(topic_mixtures.shape[1])
    dimensions = min(widths)
    if dimensions <= 0:
        return None
    # Keep the leading lexical directions and project MiniLM to the same width.
    representations = {LEXICAL: lexical.coordinates[rows, :dimensions]}
    if topic_mixtures is not None:
        topics = topic_mixtures[rows]
        if topics.shape[1] > dimensions:
            topics = TruncatedSVD(n_components=dimensions, random_state=SEED).fit_transform(topics)
        representations[LDA] = topics
    representations[MINILM] = TruncatedSVD(n_components=dimensions, random_state=SEED).fit_transform(embeddings[rows])

    metrics, scores = {}, {}
    for name, coordinates in representations.items():
        unit = normalize(coordinates)
        matrix = np.zeros((len(matched), dimensions), dtype=np.float32)
        matrix[rows] = unit - unit.mean(axis=0)
        validation_scores, scores[name] = compare_ridge_features(
            matrix, matched, column_for, validation, test,
        )
        metrics[name] = {"Validation NDCG@10": validation_scores.mean(),
                         "Public test NDCG@10": scores[name].mean()}
    # Subtract scores within each viewer before bootstrapping the encoder gap.
    differences = {"MiniLM minus TF-IDF/SVD": scores[MINILM] - scores[LEXICAL]}
    if LDA in scores:
        differences.update({"LDA minus TF-IDF/SVD": scores[LDA] - scores[LEXICAL],
                            "MiniLM minus LDA": scores[MINILM] - scores[LDA]})
    return {"metrics": metrics, "matched_titles": len(rows), "dimensions": dimensions, "full_text": True,
            "paired_differences": paired_intervals(pd.DataFrame(differences))}


def evaluate_comparisons(ranker, settings, catalog, experiment, community, full_test, full_coverage,
                         embeddings, topic_mixtures):
    """Score alternatives on the same visible histories and hidden titles as the full model."""
    column_for = ranker.titles.column_for
    validation = list(scoring_cases(experiment.validation, ranker.titles))
    test = list(scoring_cases(experiment.test, ranker.titles))
    metadata_validation, metadata_test = compare_ridge_features(
        *metadata_features(catalog), column_for, validation, test,
    )

    # Refit the synopsis-only representation and retune it on validation. The peer
    # ablation below keeps the full fit fixed and switches off text-based matching.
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
    encoders = compare_encoders(ranker.titles.text, embeddings, topic_mixtures, column_for, validation, test)
    return metadata_validation.mean(), metadata_test, ablations, encoders

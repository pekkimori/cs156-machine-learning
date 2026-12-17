"""Split reviewer histories, tune on validation, and score fixed test rankings."""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import partial
from itertools import product

import numpy as np
import pandas as pd

from .data import digest
from .features import SEED
from .ranking import (
    learn_signal_weights,
    percentile,
    review_fit,
    taste_profile,
    tuning_scales,
    weighted_signals,
)

HOLDOUT_FRACTION = 0.25
# Ridge grid: penalty and history floor. Peer grid: overlap floor, shrinkage, and prior.
REVIEW_GRID = tuple(product((0.1, 1.0, 10.0), (2, 5, 12)))
PEER_GRID = tuple(product((2, 3, 6), (5.0, 20.0), (0.5, 2.0)))
BOOTSTRAP_RESAMPLES = 2000


def split_viewers(public):
    """Reserve seeded validation and test groups of eligible reviewers."""
    # Reviewers with short histories can still supply neighbor evidence.
    eligible = sorted(key for key, ratings in public.items() if len(ratings) >= 3)
    if len(eligible) < 5:
        raise ValueError("At least five reviewers with three rated titles are needed for evaluation.")
    order = np.random.default_rng(SEED).permutation(eligible)
    n_validation = n_test = max(1, round(0.2 * len(order)))
    validation = order[:n_validation]
    test = order[n_validation:n_validation + n_test]
    reserved = set(validation) | set(test)
    return sorted(public.keys() - reserved), validation, test


@dataclass
class Case:
    """A viewer's visible profile ratings and separate held-out labels."""

    visible: dict
    held: dict


def holdout(ratings, franchises, key):
    """Hold out whole franchises and require distinct relevance levels for ranking."""
    by_group = defaultdict(list)
    for mal_id in sorted(ratings):
        by_group[franchises[mal_id]].append(mal_id)
    if len(by_group) < 2:
        return None, "fewer than two franchises"
    # A stable per-viewer seed keeps the split reproducible regardless of input order.
    seed = int(digest(f"{SEED}:{key}")[:16], 16)
    groups = np.random.default_rng(seed).permutation(sorted(by_group)).tolist()
    boundary = max(2, math.ceil(len(ratings) * HOLDOUT_FRACTION))
    # Add entire franchise groups until reaching the target. The last group stays visible.
    held_ids = set()
    for group in groups[:-1]:
        held_ids.update(by_group[group])
        if len(held_ids) >= boundary:
            break
    held = {mal_id: score for mal_id, score in ratings.items() if mal_id in held_ids}
    visible = {mal_id: score for mal_id, score in ratings.items() if mal_id not in held_ids}
    if len(set(held.values())) < 2:
        return None, "fewer than two distinct held-out ratings"
    return Case(visible, held), None


def make_cases(ratings_by_viewer, franchises):
    """Build rankable histories and tally exclusions by reason."""
    cases, excluded = [], Counter()
    for key, ratings in ratings_by_viewer.items():
        case, error = holdout(ratings, franchises, key)
        if case is None:
            excluded[error] += 1
        else:
            cases.append(case)
    return cases, excluded


def dcg_weights(n, k=10):
    """Give positions below the cutoff zero discounted gain."""
    discount = np.zeros(n)
    discount[:k] = 1 / np.log2(2 + np.arange(min(n, k)))
    return discount


def tie_averaged_ndcg(scores, relevance):
    # relevance is aligned with candidate IDs; sorting scores places each gain at rank j.
    d_j = dcg_weights(len(relevance))
    IDCG_u = np.sort(relevance)[::-1] @ d_j  # Discounted gain from ideal relevance order.
    order = np.argsort(-np.asarray(scores), kind="stable")
    score_order = scores[order]
    starts = np.r_[0, np.flatnonzero(score_order[1:] != score_order[:-1]) + 1]
    # Each tied position receives the mean relevance of that tie group.
    sizes = np.diff(np.r_[starts, len(order)])
    g_uj = relevance[order]  # Held-out relevance at each predicted position j.
    tied_mean_gain = np.add.reduceat(g_uj, starts) / sizes
    DCG_u = tied_mean_gain @ np.add.reduceat(d_j, starts)
    return float(DCG_u / IDCG_u) if IDCG_u > 0 else 0.0


@dataclass
class Experiment:
    """Training inputs, disjoint evaluation cases, and counts for the report."""

    training_reviews: pd.DataFrame
    training_histories: list
    validation: list
    test: list
    split_summary: list


def split_experiment(dataset):
    """Keep reserved accounts out of both the shared features and the peer pool."""
    train, validation, test = split_viewers(dataset.public)
    assert set(train).isdisjoint(validation) and set(train).isdisjoint(test)
    assert set(validation).isdisjoint(test) and dataset.personal_key not in dataset.public
    reserved = set(validation) | set(test) | {dataset.personal_key}
    # Remove all reserved authors' reviews, including prose and aspect scores.
    reviews = dataset.reviews.loc[~dataset.reviews["author"].isin(reserved)]
    franchises = dataset.catalog.set_index("mal_id")["franchise"].to_dict()

    summary = [{"Split": "Training", "Assigned reviewers": len(train),
                "Evaluated reviewers": None, "Excluded reviewers": None,
                "Held-out ratings": None}]
    case_sets = []
    for label, keys in [("Validation", validation), ("Public test", test)]:
        cases, excluded = make_cases({key: dataset.public[key] for key in keys}, franchises)
        if not cases:
            raise ValueError(f"No eligible histories in {label.lower()}.")
        for case in cases:
            assert {franchises[key] for key in case.visible}.isdisjoint(
                franchises[key] for key in case.held
            )
        case_sets.append(cases)
        summary.append({"Split": label, "Assigned reviewers": len(keys),
                        "Evaluated reviewers": len(cases),
                        "Excluded reviewers": sum(excluded.values()),
                        "Held-out ratings": sum(len(case.held) for case in cases)})
    return Experiment(reviews, [dataset.public[key] for key in train], *case_sets, summary)


@dataclass
class ScoringCase:
    """Visible inputs and catalog row numbers with aligned relevance for evaluation."""

    visible: dict
    candidates: np.ndarray
    relevance: np.ndarray


def scoring_cases(cases, titles):
    """Align held-out relevance to catalog rows for all comparisons."""
    for case in cases:
        ids = sorted(case.held)
        candidates = np.asarray([titles.column_for[mal_id] for mal_id in ids], dtype=int)
        # Calibrate gains against the visible rating scale so scores reflect viewer habits.
        relevance = percentile([case.held[mal_id] for mal_id in ids], case.visible.values())
        yield ScoringCase(case.visible, candidates, relevance)


@dataclass(frozen=True)
class Settings:
    """Parameters and blend statistics selected once on validation."""

    review: tuple
    peers: tuple
    scales: tuple
    weights: tuple


def best_config(grid, predictions, cases):
    """Score one signal at a time and keep the first setting among numerical ties."""
    winner, best_ndcg = None, -np.inf
    for config in grid:
        scores = [tie_averaged_ndcg(predict(config), case.relevance)
                  for predict, case in zip(predictions, cases)]
        mean = np.mean(scores)
        if mean > best_ndcg + 1e-12:
            winner, best_ndcg = config, mean
    return winner


def tune(ranker, validation):
    """Select ridge and peer settings, then fit the blend on validation pairs."""
    cases = list(scoring_cases(validation, ranker.titles))
    neighbors = ranker.neighbors

    def review_scores(case, config):
        return review_fit(ranker.titles, case.visible, case.candidates, config)[0]

    def peer_scores(overlap, matches, candidates, config):
        return neighbors.predict(overlap, matches, config, candidates)[0]

    review_predictors = [partial(review_scores, case) for case in cases]
    peer_predictors = []
    for case in cases:
        # Reuse overlap and text matches across grid points. Only weighting changes.
        profile = taste_profile(case.visible, "", ranker.titles)
        peer_predictors.append(partial(
            peer_scores, neighbors.overlap(case.visible),
            neighbors.profile_matches(profile), case.candidates,
        ))
    review = best_config(REVIEW_GRID, review_predictors, cases)
    peers = best_config(PEER_GRID, peer_predictors, cases)
    terms = [ranker.terms(case.visible, case.candidates, review, peers)[0] for case in cases]
    scales = tuning_scales(terms)
    weights = learn_signal_weights(terms, cases, scales)
    return Settings(review, peers, scales, tuple(weights))


def evaluate(ranker, settings, cases, community_scores):
    """Measure NDCG and evidence coverage on one split with fixed settings."""
    metrics, coverage, any_coverage = evaluate_viewers(ranker, settings, cases, community_scores)
    return metrics.mean(), coverage, any_coverage


def evaluate_viewers(ranker, settings, cases, community_scores, *, taste_matches=True):
    """Return one metric row per viewer, in the same order as cases."""
    metrics = []
    supported_by_signal = np.zeros(len(settings.weights), dtype=int)
    supported_titles = total = 0
    for case in scoring_cases(cases, ranker.titles):
        terms, _, _ = ranker.terms(case.visible, case.candidates, settings.review, settings.peers,
                                   taste_matches=taste_matches)
        contributions, supported, _ = weighted_signals(terms, settings.scales, settings.weights)
        community = community_scores[case.candidates]
        # Missing published scores share the bottom rank.
        community = np.where(np.isfinite(community), community, -np.inf)
        scores = {
            "Personalized ranker": contributions.sum(axis=1),
            "MAL community score": community,
            "All titles tied": np.zeros(len(case.candidates)),
        }
        metrics.append({name: tie_averaged_ndcg(prediction, case.relevance)
                        for name, prediction in scores.items()})
        # Coverage counts viewer–title pairs. The caller averages NDCG by viewer.
        supported_by_signal += [available.sum() for _, available in terms]
        supported_titles += supported.sum()
        total += len(case.candidates)
    return pd.DataFrame(metrics), supported_by_signal / total, supported_titles / total


def summarize_test_viewers(metrics, cases):
    """Summarize paired ranking differences and test sizes without recording viewer IDs."""
    delta = metrics["Personalized ranker"] - metrics["MAL community score"]
    tolerance = 1e-12
    baselines = [label for label in metrics if label != "Personalized ranker"]
    differences = metrics[baselines].rsub(metrics["Personalized ranker"], axis="index")
    return {
        "comparison_with_community": {
            "Higher": int((delta > tolerance).sum()),
            "Tied": int((delta.abs() <= tolerance).sum()),
            "Lower": int((delta < -tolerance).sum()),
        },
        "held_out_titles_per_viewer": dict(sorted(Counter(len(case.held) for case in cases).items())),
        "paired_differences": paired_intervals(differences),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
    }


def paired_intervals(differences):
    """Resample matched viewers and report percentile intervals for mean score gaps."""
    n = len(differences)
    # Sample viewer rows with replacement and reuse those draws across comparisons.
    draws = np.random.default_rng(SEED).integers(n, size=(BOOTSTRAP_RESAMPLES, n))
    intervals = {}
    for label, column in differences.items():
        values = column.to_numpy()
        low, high = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
        intervals[label] = {"mean": float(values.mean()), "low": float(low), "high": float(high)}
    return intervals

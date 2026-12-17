"""Learn text topics and relate them to differences in rating percentiles."""

from itertools import chain

import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import KFold
from sklearn.preprocessing import normalize

from .encoders import full_text_vectors
from .features import SEED, TEXT_STOP_WORDS
from .ranking import fit_preference_weights, percentile

TOPICS = 16
TOPIC_SHIFT = "Topic share change per +10 gap pp"
GAP_ERROR = "Held-out MAE (pp)"
# Keep labels focused on subject matter rather than generic review reactions.
TOPIC_STOP_WORDS = sorted(set(TEXT_STOP_WORDS) | {
    "actually", "awesome", "didn", "doesn", "don", "enjoy", "enjoyable", "enjoyed",
    "enjoyment", "felt", "good", "great", "honestly", "isn", "just", "like", "looked",
    "personally", "pretty", "probably", "quality", "quite", "really", "stuff", "thing",
    "things", "think", "thought", "wasn", "watch", "watched", "watching",
})


def fit_topics(synopses, reviews):
    """Learn topics from source-level word counts, then give each title one mixture."""
    vectorizer = CountVectorizer(
        stop_words=TOPIC_STOP_WORDS, token_pattern=r"(?u)\b[^\W\d_]{3,}\b",
        strip_accents="unicode", min_df=2, max_df=0.95, max_features=16_000, dtype=np.float32,
    )
    try:
        counts = vectorizer.fit_transform(chain(synopses, reviews)).tocsr()
    except ValueError as error:
        if "empty vocabulary" in str(error) or "no terms remain" in str(error).lower():
            return None
        raise
    observed = counts.getnnz(axis=1) > 0
    n_topics = min(TOPICS, int(observed.sum()), counts.shape[1])
    if n_topics < 2:
        return None
    model = LatentDirichletAllocation(
        n_components=n_topics, learning_method="online", max_iter=5, random_state=SEED,
    )
    # Give the two sources equal total weight when fitting the topics. Keep every
    # retained token and use the original counts to infer each document's mixture.
    n_titles = len(synopses)
    source_totals = np.array([counts[:n_titles].sum(), counts[n_titles:].sum()], dtype=np.float32)
    source_weights = np.ones(2, dtype=np.float32)
    np.divide(source_totals[source_totals > 0].min(), source_totals,
              out=source_weights, where=source_totals > 0)
    weighted_counts = counts.multiply(np.repeat(source_weights, n_titles)[:, None]).tocsr()
    order = np.random.default_rng(SEED).permutation(np.flatnonzero(observed))
    model.fit(weighted_counts[order])
    mixtures = np.zeros((counts.shape[0], n_topics), dtype=np.float32)
    mixtures[observed] = model.transform(counts[observed])
    # Average source mixtures so a long stack of reviews cannot swamp the synopsis.
    synopsis_mix, review_mix = np.split(mixtures, 2)
    has_synopsis, has_reviews = np.split(observed, 2)
    source_count = has_synopsis.astype(int) + has_reviews
    by_title = synopsis_mix + review_mix
    np.divide(by_title, source_count[:, None], out=by_title, where=source_count[:, None] > 0)

    # Rank words by a mix of their topic probability and specificity to that topic.
    log_prob = np.log(model.components_ / model.components_.sum(axis=1, keepdims=True))
    log_background = np.log(np.asarray(weighted_counts.sum(axis=0)).ravel() / weighted_counts.sum())
    relevance = log_prob - 0.35 * log_background
    vocabulary = vectorizer.get_feature_names_out()
    keywords = [", ".join(vocabulary[np.argsort(-topic, kind="stable")[:7]]) for topic in relevance]
    return by_title, keywords, has_synopsis, has_reviews


def rating_gap(ratings, reference):
    """Compare a title's standing on the viewer and MAL rating scales."""
    return percentile(ratings[:, 0], reference[:, 0]) - percentile(ratings[:, 1], reference[:, 1])


def gap_prediction_errors(ratings, representations):
    """Estimate rating percentiles and fit ridge models within each training fold."""
    folds = min(5, len(ratings))
    if folds < 3:
        return pd.Series(dtype=float, name=GAP_ERROR)
    split = KFold(n_splits=folds, shuffle=True, random_state=SEED)
    errors = dict.fromkeys(("Training mean", *representations), 0.0)
    for train, held in split.split(ratings):
        observed = rating_gap(ratings[train], ratings[train])
        target = rating_gap(ratings[held], ratings[train])
        errors["Training mean"] += np.abs(target - observed.mean()).sum()
        for name, matrix in representations.items():
            coefficients, intercept = fit_preference_weights(matrix[train], observed, penalty=1.0)
            predicted = intercept + matrix[held] @ coefficients
            errors[name] += np.abs(target - predicted).sum()
    return pd.Series(errors, name=GAP_ERROR) * (100 / len(ratings))


def contrast_taste(dataset, documents, topic_fit, embeddings=None):
    """Measure how topic shares and text predictions vary with the preference gap."""
    catalog = dataset.catalog[["mal_id", "title", "community_score"]]
    personal = catalog["mal_id"].map(dataset.personal).to_numpy(dtype=float, na_value=np.nan)
    community = catalog["community_score"].to_numpy(dtype=float, na_value=np.nan)
    ratings = np.column_stack((personal, community))
    rows = np.flatnonzero(np.isfinite(ratings).all(axis=1))
    result = {"rated_titles": len(rows)}
    if not len(rows) or topic_fit is None:
        return result
    mixtures, keywords, has_synopsis, has_reviews = topic_fit
    if embeddings is None:
        contextual = full_text_vectors(*([source[row] for row in rows] for source in documents))
    else:
        contextual = embeddings[rows]
    shared = (has_synopsis | has_reviews)[rows] & np.any(contextual, axis=1)
    rows = rows[shared]
    result["matched_titles"] = len(rows)
    if len(rows) < 2:
        return result

    ratings = ratings[rows]
    gaps = rating_gap(ratings, ratings)
    centered = gaps - gaps.mean()
    energy = centered @ centered
    if energy <= 1e-12:
        return result

    catalog = catalog.iloc[rows]
    contextual = contextual[shared]
    mixtures = mixtures[rows]
    shifts = 10 * (centered @ mixtures) / energy
    topics = pd.DataFrame({
        "Keywords": keywords, TOPIC_SHIFT: shifts,
    }, index=pd.RangeIndex(1, len(keywords) + 1, name="Topic"))
    comparison = gap_prediction_errors(ratings, {"LDA": normalize(mixtures), "MiniLM": contextual})

    examples = []
    average_topics = mixtures.mean(axis=0)
    for row in np.argsort(-gaps, kind="stable")[:5]:
        topic = int(np.argmax(mixtures[row] - average_topics))
        similarities = contextual @ contextual[row]
        similarities[row] = -np.inf
        closest = int(similarities.argmax())
        examples.append({
            "Anime": catalog.iloc[row]["title"], "Your score": ratings[row, 0], "MAL snapshot": ratings[row, 1],
            "Percentile gap (pp)": 100 * gaps[row], "LDA topic": topic + 1,
            "Closest title by MiniLM": catalog.iloc[closest]["title"], "Neighbor gap (pp)": 100 * gaps[closest],
        })
    result.update({
        "topics": topics.sort_values(TOPIC_SHIFT, ascending=False), "comparison": comparison,
        "examples": pd.DataFrame(examples).set_index("Anime"),
    })
    return result

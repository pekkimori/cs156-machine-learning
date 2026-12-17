"""Apply optional user preferences and explain the resulting recommendations."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import REVIEW_DIMENSIONS
from .ranking import RANKING_SIGNALS, validate_weights, weighted_signals


@dataclass
class Recommendation:
    """Ranked titles, fitted preferences, and signal contributions for display."""

    titles: pd.DataFrame
    shares: pd.DataFrame
    profile: pd.DataFrame
    components: pd.DataFrame
    contributions: pd.DataFrame
    matched_peers: int
    matched_query: bool


def weighted_aspects(titles, weights):
    # Sum only observed dimensions and keep the fraction of requested weight covered.
    observed = titles.score_counts.to_numpy() > 0
    support = observed @ weights
    totals = titles.score_means.fillna(0).to_numpy() @ weights
    means = np.divide(totals, support, out=np.full(len(titles.title_ids), np.nan), where=support > 0)
    return means, support


def stated_signal(values, available, columns, support=None):
    """Calibrate a stated preference across the catalog, then select candidate rows."""
    centered = np.zeros(len(values))
    observed = values[available]
    scale = observed.std() if observed.size else 0.0
    if scale <= 1e-12:
        # A constant preference score cannot distinguish candidates.
        return (centered[columns], np.zeros(len(columns), dtype=bool)), 0.0
    centered[available] = (observed - observed.mean()) / scale
    if support is not None:
        # Attenuate standardized scores that cover only some requested aspects.
        centered *= support
    return (centered[columns], available[columns]), 1.0


def recommend(data, ranker, settings, top_k, *, preference_text="", aspect_weights=None,
              rank_weights=None):
    """Rank unstarted titles and return an audit table for the recommendation demo."""
    titles = ranker.titles
    content_space = titles.text
    # Aspect weights change a score signal. Ranking weights set the blend shares.
    weights = validate_weights(aspect_weights or {}, REVIEW_DIMENSIONS)
    if rank_weights is None:
        rank_weights = dict(zip(RANKING_SIGNALS, settings.weights))
    ranking_weights = validate_weights(rank_weights, RANKING_SIGNALS)
    if not ranking_weights.any():
        raise ValueError("Give at least one ranking signal a positive weight.")

    # The demo searches all unstarted titles, using the same aligned rows as evaluation.
    candidates = np.flatnonzero(~np.isin(titles.title_ids, list(data.started)))
    terms, coefficients, matched_peers = ranker.terms(
        data.personal, candidates, settings.review, settings.peers, preference_text,
    )
    terms, scales = list(terms), list(settings.scales)
    weighted_scores, score_support = weighted_aspects(titles, weights)
    # A usable stated signal replaces its learned counterpart. The peer signal
    # already incorporates any usable theme through the viewer's taste profile.
    if weights.any():
        terms[0], scales[0] = stated_signal(weighted_scores, score_support > 0, candidates, score_support)
    query = content_space.query(preference_text)
    if query.any():
        terms[1], scales[1] = stated_signal(
            content_space.coordinates @ query, content_space.available, candidates,
        )

    contributions, usable, effective = weighted_signals(terms, scales, ranking_weights)
    overall = contributions.sum(axis=1)
    eligible = np.flatnonzero(usable)
    # Sort by descending blend score, then ascending MAL ID for reproducible ties.
    tie_ids = titles.title_ids[candidates[eligible]].astype(int)
    order = eligible[np.lexsort((tie_ids, -overall[eligible]))[:top_k]]
    records = []
    for rank, row in enumerate(order, 1):
        column = candidates[row]
        anime = data.catalog.iloc[column]
        # Attribute the recommendation to the largest positive contribution.
        signal = int(np.argmax(contributions[row]))
        if contributions[row, signal] <= 0:
            reason = "Ranked on the available preference signals."
        elif signal == 0:
            if weights.any():
                reason = "Its review scores fit the dimensions you prioritized."
            else:
                width = len(REVIEW_DIMENSIONS)
                x = titles.matrix[column, :width]
                supported = titles.score_counts.iloc[column].to_numpy() > 0
                # Identify the observed review aspect with the largest positive dot-product term.
                positive = np.where(supported, x * coefficients[:width], 0)
                metric = int(np.argmax(positive))
                reason = "Its review scores fit your rating history."
                if positive[metric] > 0:
                    reason = f"Reviewers’ {REVIEW_DIMENSIONS[metric].lower()} scores raised your predicted fit."
        elif signal == 1:
            reason = ("Its text matches the themes you entered." if query.any()
                      else "Its learned text features fit your rating history.")
        else:
            reason = "Similar reviewers rated it above their usual scores."
        record = {
            "Rank": rank, "Anime": anime["title"], "Ranking score": overall[row],
            "Why it ranked": reason, **titles.score_means.iloc[column].to_dict(),
            "MAL link": f"https://myanimelist.net/anime/{anime['mal_id']}",
        }
        if weights.any():
            record.update({"Weighted review score": weighted_scores[column],
                           "Weight covered": score_support[column]})
        records.append(record)

    columns = ["Rank", "Anime", "Ranking score", *REVIEW_DIMENSIONS]
    if weights.any():
        columns.extend(["Weighted review score", "Weight covered"])
    columns.extend(["Why it ranked", "MAL link"])
    result = pd.DataFrame(records, columns=columns)

    shares = pd.DataFrame({"Requested share": ranking_weights, "Applied share": effective},
                          index=pd.Index(RANKING_SIGNALS, name="Ranking signal"))
    profile = pd.DataFrame(index=pd.Index(REVIEW_DIMENSIONS, name="Review dimension"))
    components = pd.DataFrame()
    if coefficients is not None:
        # Report effect per standard deviation for scores and the strongest text directions.
        profile["Learned effect per standard deviation"] = coefficients[:len(REVIEW_DIMENSIONS)]
        text_weights = coefficients[len(REVIEW_DIMENSIONS):]
        strongest = np.argsort(-np.abs(text_weights), kind="stable")[:3]
        components = content_space.describe_components().iloc[strongest].copy()
        components["Learned effect"] = text_weights[strongest]
    if weights.any():
        profile["Stated weight"] = weights
    detail = pd.DataFrame(contributions[order], columns=RANKING_SIGNALS,
                          index=pd.Index(result["Anime"], name="Anime"))
    return Recommendation(result, shares, profile, components, detail, matched_peers, bool(query.any()))

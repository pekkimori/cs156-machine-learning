"""Run the public ranking benchmark, explain a viewer's ranking, and try the watchlist demo."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from recommender.comparisons import METADATA, evaluate_comparisons
from recommender.data import DEFAULT_DATASET, load_dataset
from recommender.demo import recommend
from recommender.encoders import full_text_vectors
from recommender.evaluation import (
    dcg_weights,
    evaluate,
    evaluate_viewers,
    split_experiment,
    summarize_test_viewers,
    tie_averaged_ndcg,
    tune,
)
from recommender.features import build_title_features, title_documents
from recommender.interpretability import contrast_taste, fit_topics
from recommender.ranking import (
    RANKING_SIGNALS,
    Ranker,
    bounded_signals,
    centered_preferences,
    percentile,
    weighted_signals,
)

REPORT = Path(__file__).resolve().parent / "report"

# Edit these inputs to change only the personal demo.
PREFERENCE_TEXT = ""  # Example: "time travel and family drama".
ASPECT_WEIGHTS = {}  # Example: {"Story": 3, "Character": 2, "Sound": 1}.
RANK_WEIGHTS = None  # Example: {"Review scores": 3, "Text features": 2}.
TOP_K = 10


def print_table(heading, table):
    """Keep all columns and MAL URLs visible in terminal output."""
    print(f"\n{heading}")
    print(table.to_string(na_rep="—"))


def explain_viewer(dataset, ranker, settings, example):
    """Trace a validation viewer using the notation in the report."""
    titles = ranker.titles
    # H_u maps visible MAL IDs to the viewer's observed ratings r_uj.
    H_u = example.visible
    r_uj = np.asarray(list(H_u.values()), dtype=float)
    p_u = percentile(r_uj, r_uj)
    a_ut = centered_preferences(r_uj)
    print_table("Worked example: visible preferences", pd.DataFrame(
        {"r_uj · rating": r_uj, "p_u(r_uj) · percentile": p_u, "a_ut · centered": a_ut},
        index=pd.Index(H_u.keys(), name="Visible MAL ID"),
    ).head().round(4))

    # Only candidate IDs enter the scorer. The hidden ratings enter NDCG later.
    candidate_ids = sorted(example.held)
    candidate_rows = np.asarray([titles.column_for[t] for t in candidate_ids], dtype=int)
    x_t = titles.matrix[candidate_rows]
    print(f"x_t: {x_t.shape[0]} candidates × {x_t.shape[1]} features.")

    # U_u keeps visible titles with features, so m_u counts the usable ridge rows.
    U_u = [t for t in H_u if titles.available[titles.column_for[t]]]
    m_u = len(U_u)
    ridge_penalty, _ = settings.review
    raw_terms, beta_u, _ = ranker.terms(H_u, candidate_rows, settings.review, settings.peers)
    print(f"m_u = {m_u} usable visible ratings. Ridge lambda = {ridge_penalty:g}.")
    if beta_u is not None:
        # A candidate's aspect contribution is its standardized score times its coefficient.
        n_tq = titles.score_counts
        score_columns = len(n_tq.columns)
        t = candidate_ids[0]
        print_table(f"Review-score contributions for MAL ID {t}", pd.DataFrame({
            "n_tq · review count": n_tq.loc[t],
            "r_bar_tq · mean score": titles.score_means.loc[t],
            "x_tq · standardized": x_t[0, :score_columns],
            "beta_uq · fitted coefficient": beta_u[:score_columns],
            "x_tq × beta_uq": x_t[0, :score_columns] * beta_u[:score_columns],
        }).round(4))

    # Bound raw signals after scaling, then apply shares for this candidate list.
    sigma_k, w_k = settings.scales, settings.weights
    phi_utk = bounded_signals(raw_terms, sigma_k)
    contributions, _, w_tilde_uk = weighted_signals(raw_terms, sigma_k, w_k)
    S_ut = contributions.sum(axis=1)
    print_table("Fitted and applied weights", pd.DataFrame({
        "sigma_k · validation scale": sigma_k,
        "w_k · validation share": w_k,
        "w_tilde_uk · applied share": w_tilde_uk,
    }, index=pd.Index(RANKING_SIGNALS, name="Signal k")).round(4))
    # The third signal is P_ut, the match-weighted preference from training peers.
    candidate_summary = pd.DataFrame({
        "Title": dataset.catalog.iloc[candidate_rows]["title"].to_numpy(),
        "P_ut · raw peer signal": raw_terms[2][0],
        "phi_ut3 · bounded peer signal": phi_utk[:, 2],
        "Peer contribution": contributions[:, 2],
        "S_ut · sort score": S_ut,
    }, index=pd.Index(candidate_ids, name="Candidate MAL ID"))
    print_table("Highest-scoring candidates",
                candidate_summary.sort_values("S_ut · sort score", ascending=False).head().round(4))

    # Convert hidden ratings to relevance using the same visible reference scale.
    M_u = len(candidate_ids)
    r_ut = np.asarray([example.held[t] for t in candidate_ids], dtype=float)
    held_out_gain = percentile(r_ut, r_uj)
    d_j = dcg_weights(M_u)
    ndcg_u = tie_averaged_ndcg(S_ut, held_out_gain)
    print(f"NDCG@10 for this viewer: {ndcg_u:.4f} over M_u = {M_u} held-out titles.")
    print_table("Discounts for ranked positions", pd.Series(
        d_j[:10], index=pd.RangeIndex(1, min(10, M_u) + 1, name="Rank j"),
        name="d_j · discount",
    ).round(4).to_frame())


def show_demo(dataset, demo):
    """Print the watchlist source, fitted preferences, and recommendation details."""
    print(f"\nDemo source: {dataset.personal_source}. "
          f"{len(dataset.personal):,} ratings match the catalog. "
          f"Found {demo.matched_peers:,} taste-profile matches.")
    if dataset.personal_source == "Kaggle reviews":
        print("Watch status for titles outside the review history is unknown.")
    if PREFERENCE_TEXT.strip() and not demo.matched_query:
        print("The preference text had no terms in the learned vocabulary.")
    print_table("Demo signal shares", demo.shares.round(3))
    if not demo.profile.empty:
        print_table("Demo review preferences", demo.profile.round(4))
    if not demo.components.empty:
        print_table("Demo text preferences", demo.components.round(4))
    if demo.titles.empty:
        print("No unstarted titles had evidence for the enabled signals.")
    else:
        print_table("Recommendations", demo.titles.set_index("Rank").round(3))
        print_table("Recommendation contributions", demo.contributions.round(4))


def show_taste(dataset, documents, topic_fit, embeddings=None):
    """Display how topics vary with the gap between personal and MAL percentiles."""
    print(f"\nTaste analysis from {dataset.personal_source} and the MAL snapshot", flush=True)
    print("The preference gap is your rating percentile minus the MAL score percentile across the same titles.",
          flush=True)
    analysis = contrast_taste(dataset, documents, topic_fit, embeddings)
    print(f'{analysis["rated_titles"]:,} rated titles had MAL snapshot scores. '
          f'Both text models covered {analysis.get("matched_titles", 0):,}.')
    if "topics" not in analysis:
        print("The contrast needs usable text and variation in the preference gaps across rated titles.")
        return analysis

    topics = analysis["topics"]
    example_ids = analysis["examples"]["LDA topic"].tolist()
    # Keep the greatest contrasts and include every topic cited by a title example.
    display_ids = set(topics.head(3).index) | set(topics.tail(3).index) | set(example_ids)
    print_table("Genres and themes inferred by LDA from the prose", topics.loc[
        topics.index.isin(display_ids),
    ].round(2))
    if not analysis["comparison"].empty:
        print_table("Held-out preference gap prediction error on the same titles", analysis["comparison"].round(3))

    print_table("Titles with the largest percentile gaps and their MiniLM neighbors",
                analysis["examples"].round(3))
    return analysis


def run(dataset_path, username, *, watchlist, fetch_list, taste_only=False):
    """Run every experiment stage and write the aggregate report data."""
    dataset = load_dataset(dataset_path, username, imported=watchlist, fetch_list=fetch_list)
    experiment = split_experiment(dataset)
    documents = title_documents(dataset.catalog, experiment.training_reviews)
    if taste_only:
        with threadpool_limits(limits=2):
            show_taste(dataset, documents, fit_topics(*documents))
        return

    # Training reviews supply score means and review prose. Training histories supply peers.
    # Limit numerical threads during the many small per-viewer fits.
    with threadpool_limits(limits=2):
        titles = build_title_features(dataset.catalog, experiment.training_reviews, documents=documents)
        ranker = Ranker(titles, experiment.training_histories)
    split_table = pd.DataFrame(experiment.split_summary).set_index("Split").convert_dtypes()
    print_table("Reviewer splits", split_table)
    print_table("Training review-score coverage", pd.DataFrame({
        "Training scores": titles.score_counts.sum(),
        "Titles with a score": titles.score_counts.gt(0).sum(),
    }))
    print_table("First five text components", titles.text.describe_components().head(5))
    print("\nPreparing MiniLM embeddings from complete synopses and training-review prose.", flush=True)
    embeddings = full_text_vectors(*documents)
    print("Fitting LDA on the same synopsis and review corpus.", flush=True)
    with threadpool_limits(limits=2):
        topic_fit = fit_topics(*documents)
    topic_mixtures = topic_fit[0] if topic_fit is not None else None

    # Freeze the settings selected on validation before evaluating public test viewers.
    # Keep one score per test viewer so comparisons can use paired differences.
    community = dataset.catalog["community_score"].to_numpy(dtype=float)
    with threadpool_limits(limits=2):
        settings = tune(ranker, experiment.validation)
        validation, _, _ = evaluate(ranker, settings, experiment.validation, community)
        test_viewers, coverage, any_coverage = evaluate_viewers(ranker, settings, experiment.test, community)
        metadata_validation, metadata_test, ablations, encoder_comparison = evaluate_comparisons(
            ranker, settings, dataset.catalog, experiment, community, test_viewers, coverage, embeddings, topic_mixtures,
        )
    validation.loc[METADATA] = metadata_validation
    test_viewers[METADATA] = metadata_test
    metrics = pd.DataFrame({"Validation NDCG@10": validation, "Public test NDCG@10": test_viewers.mean()})
    print_table("Ranking performance", metrics.round(4))
    print_table("Signal ablations", pd.DataFrame(ablations).T.rename(columns={
        "variant_validation": "Variant validation NDCG@10", "variant_test": "Variant test NDCG@10",
        "coverage_before": "Signal coverage before", "coverage_after": "Signal coverage after",
        "mean": "Paired test change", "low": "95% interval low", "high": "95% interval high",
    }).round(4))
    if encoder_comparison:
        print_table("Full-text encoder comparison", pd.DataFrame(encoder_comparison["metrics"]).T.round(4))
        print(f'{encoder_comparison["matched_titles"]:,} matched titles, '
              f'{encoder_comparison["dimensions"]} features per encoder.')
        print_table("Paired public test differences", pd.DataFrame(encoder_comparison["paired_differences"]).T.round(4))
    print_table("Signal scales, shares, and support", pd.DataFrame({
        "Validation scale": [f"{value:.4f}" for value in settings.scales],
        "Blend weight": [f"{value:.1%}" for value in settings.weights],
        "Test coverage": [f"{value:.1%}" for value in coverage],
    }, index=pd.Index(RANKING_SIGNALS, name="Signal")))
    print(f"At least one enabled signal supported {any_coverage:.1%} of held-out titles.")

    # Use the longest validation history to illustrate the fit. Stated preferences
    # enter only the personal demo, after all public evaluation is complete.
    example = max(experiment.validation, key=lambda case: len(case.visible))
    with threadpool_limits(limits=2):
        explain_viewer(dataset, ranker, settings, example)
        demo = recommend(dataset, ranker, settings, TOP_K, preference_text=PREFERENCE_TEXT,
                         aspect_weights=ASPECT_WEIGHTS, rank_weights=RANK_WEIGHTS)
    show_demo(dataset, demo)
    with threadpool_limits(limits=2):
        taste = show_taste(dataset, documents, topic_fit, embeddings)

    # Preserve the aggregate schema consumed by make_figures.py. Viewer histories
    # stay in memory, and the printed tables can round values without altering the export.
    results = {
        "metrics": json.loads(metrics.to_json(orient="index", double_precision=12)),
        "ablations": ablations,
        "encoder_comparison": encoder_comparison,
        "signal_scales": dict(zip(RANKING_SIGNALS, settings.scales)),
        "blend_weights": dict(zip(RANKING_SIGNALS, settings.weights)),
        "signal_coverage": dict(zip(RANKING_SIGNALS, coverage)),
        "any_coverage": any_coverage,
        "split_summary": experiment.split_summary,
        "training_reviews": len(experiment.training_reviews),
        "catalog_titles": len(dataset.catalog),
        "review_count": len(dataset.reviews),
        "text_titles": int(titles.text.available.sum()),
        "text_dimensions": titles.text.coordinates.shape[1],
        "personal_model": {
            "ridge_penalty": settings.review[0],
            "min_history": settings.review[1],
            "peer_min_overlap": settings.peers[0],
            "peer_overlap_shrink": settings.peers[1],
            "peer_evidence_prior": settings.peers[2],
        },
        "rating_source": dataset.personal_source,
        "personal_ratings": len(dataset.personal),
        "top_title": demo.titles.iloc[0]["Anime"] if not demo.titles.empty else None,
        "score_coefficients": demo.profile.get(
            "Learned effect per standard deviation", pd.Series(dtype=float),
        ).to_dict(),
        "public_test_viewers": summarize_test_viewers(test_viewers, experiment.test),
    }
    if "topics" in taste:
        results["taste_analysis"] = {
            "rated_titles": taste["rated_titles"],
            "matched_titles": taste["matched_titles"],
            "topic_count": len(taste["topics"]),
            "topics": json.loads(taste["topics"].reset_index().to_json(orient="records", double_precision=12)),
            "held_out_mae_pp": json.loads(taste["comparison"].to_json(double_precision=12)),
        }
    REPORT.mkdir(exist_ok=True)
    result_path = REPORT / "results.json"
    result_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nSaved aggregate results to {result_path}")


def main():
    """Parse dataset and watchlist inputs for a terminal run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                        help="Kaggle ZIP or directory containing the three snapshot CSVs.")
    parser.add_argument("--username", default="PEKKIMORI_", help="MyAnimeList account for the demo.")
    parser.add_argument("--watchlist", type=Path, help="Local MAL XML, XML.GZ, or CSV export.")
    parser.add_argument("--no-fetch", action="store_true",
                        help="Use snapshot reviews for the demo when no watchlist is supplied.")
    parser.add_argument("--taste-only", action="store_true",
                        help="Run the LDA and MiniLM taste contrast without the public ranking benchmark.")
    args = parser.parse_args()
    run(args.dataset, args.username, watchlist=args.watchlist, fetch_list=not args.no_fetch,
        taste_only=args.taste_only)


if __name__ == "__main__":
    main()

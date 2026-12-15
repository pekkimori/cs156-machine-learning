"""Build the report's LaTeX inputs and figures."""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter
import numpy as np

from recommender.comparisons import METADATA
from recommender.ranking import RANKING_SIGNALS, percentile

REPORT = Path(__file__).resolve().parent / "report"
INK = "#253744"
SCORE = "#0065c2"
TEXT = "#28762b"
PEERS = "#c45100"
MUTED = "#687884"
GRID = "#dce4eb"


def escape_tex(value):
    replacements = {
        "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
        "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
        "\\": r"\textbackslash{}",
    }
    return "".join(replacements.get(char, char) for char in value)


def write_values(results):
    splits = {row["Split"]: row for row in results["split_summary"]}
    test_summary = results["public_test_viewers"]
    test_viewers = splits["Public test"]["Evaluated reviewers"]
    two_title_viewers = test_summary["held_out_titles_per_viewer"].get("2", 0)
    peer_scale = results["signal_scales"]["Similar reviewers"]
    peer_share = results["blend_weights"]["Similar reviewers"]
    peer_example = 0.10 / peer_scale if peer_scale else 0.0
    values = {
        "CatalogCount": f'{results["catalog_titles"]:,}',
        "ReviewCount": f'{results["review_count"]:,}',
        "TrainingReviews": f'{results["training_reviews"]:,}',
        "TrainViewers": f'{splits["Training"]["Assigned reviewers"]:,}',
        "TextCount": f'{results["text_titles"]:,}',
        "TextDimensions": results["text_dimensions"],
        "Penalty": f'{results["personal_model"]["ridge_penalty"]:g}',
        "MinHistory": results["personal_model"]["min_history"],
        "MinOverlap": results["personal_model"]["peer_min_overlap"],
        "OverlapShrink": f'{results["personal_model"]["peer_overlap_shrink"]:g}',
        "EvidencePrior": f'{results["personal_model"]["peer_evidence_prior"]:g}',
        "TestViewers": f"{test_viewers:,}",
        "TestTitles": f'{splits["Public test"]["Held-out ratings"]:,}',
        "TestTwoTitles": f"{two_title_viewers / test_viewers:.1%}",
        "TestBootstrapResamples": f'{test_summary.get("bootstrap_resamples", 0):,}',
        "HasPairedIntervals": int("paired_differences" in test_summary),
        "HasPeerScale": int(peer_scale > 0),
        "PeerScale": f"{peer_scale:.4f}",
        "PeerShare": f"{peer_share:.4f}",
        "PeerScaledExample": f"{peer_example:.3f}",
        "PeerBoundedExample": f"{math.tanh(peer_example):.3f}",
        "PeerContributionExample": f"{peer_share * math.tanh(peer_example):.3f}",
        "AnyCoverage": f'{results["any_coverage"]:.1%}',
        "NoCoverage": f'{1 - results["any_coverage"]:.1%}',
        "DemoRatings": f'{results["personal_ratings"]:,}',
        "DemoSource": results["rating_source"],
        "DemoTop": results["top_title"] or "No eligible title",
    }
    encoder = results["encoder_comparison"]
    values["HasEncoderComparison"] = int(encoder is not None)
    if encoder is not None:
        values["MatchedSynopses"] = f'{encoder["matched_titles"]:,}'
        values["EncoderDimensions"] = encoder["dimensions"]
        for name, key in [("EncoderGap", "mean"), ("EncoderLow", "low"), ("EncoderHigh", "high")]:
            values[name] = f'{encoder["paired_difference"][key]:+.5f}'
        values["EncoderIntervalIncludesZero"] = int(
            encoder["paired_difference"]["low"] <= 0 <= encoder["paired_difference"]["high"]
        )
    lines = ["% Generated from results.json by make_figures.py."]
    for name, value in values.items():
        lines.append(rf"\newcommand{{\{name}}}{{{escape_tex(str(value))}}}")

    # Keep numeric cells aligned with the notebook's metric and signal labels.
    for name, table in [
        ("MetricRows", results["metrics"]), ("SignalRows", results["blend_weights"]),
        ("EncoderRows", encoder["metrics"] if encoder is not None else {}),
    ]:
        lines.append(rf"\newcommand{{\{name}}}{{")
        for label, value in table.items():
            if name != "SignalRows":
                columns = [f'{value["Validation NDCG@10"]:.4f}', f'{value["Public test NDCG@10"]:.4f}']
            else:
                columns = [
                    f'{results["signal_scales"][label]:.4f}',
                    escape_tex(f"{value:.1%}"),
                    escape_tex(f'{results["signal_coverage"][label]:.1%}'),
                ]
            lines.append("  " + " & ".join([escape_tex(label), *columns]) + r" \\")
        lines.append("}")
    lines.append(r"\newcommand{\AblationRows}{")
    for label, row in results["ablations"].items():
        cells = [
            label, f'{row["variant_test"]:.4f}', f'{row["mean"]:+.5f}',
            f'[{row["low"]:+.5f}, {row["high"]:+.5f}]',
            rf'{escape_tex(f"{row["coverage_before"]:.1%}")} $\to$ '
            + escape_tex(f'{row["coverage_after"]:.1%}'),
        ]
        lines.append("  " + " & ".join(cells) + r" \\")
    lines.append("}")
    (REPORT / "result-values.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def style_axes(ax, *, grid="x"):
    ax.tick_params(labelsize=9, colors=INK, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID, linewidth=0.7)


def save_figure(fig, filename):
    path = REPORT / "figures" / filename
    path.parent.mkdir(exist_ok=True)
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def plot_coefficients(effects):
    fig, ax = plt.subplots(figsize=(4.45, 2.0), layout="constrained")
    style_axes(ax)
    ax.axvline(0, color=INK, linewidth=0.8)
    if effects:
        labels, values = zip(*sorted(effects.items(), key=lambda item: item[1], reverse=True))
        bars = ax.barh(labels, values, color=[SCORE if value >= 0 else PEERS for value in values],
                       height=0.59)
        ax.bar_label(bars, fmt="%+.3f", padding=4, fontsize=9, color=INK)
        extent = max(0.01, max(abs(value) for value in values))
        ax.set_xlim(-1.38 * extent, 1.38 * extent)
        ax.invert_yaxis()
        ax.xaxis.set_major_locator(MaxNLocator(5, symmetric=True))
        ax.set_xlabel("Change in predicted preference per +1 SD", fontsize=9, color=INK)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "The demo history supplied no fitted coefficients.",
                ha="center", va="center", transform=ax.transAxes)
    save_figure(fig, "demo-coefficients.pdf")


def plot_rating_scale():
    fig, ax = plt.subplots(figsize=(6.8, 2.35), layout="constrained")
    style_axes(ax, grid="y")
    possible_ratings = np.arange(1, 11)
    histories = [
        ([3, 4, 5, 6, 8], SCORE, "o", "-"),
        ([8, 9, 9, 10, 10], PEERS, "s", "--"),
    ]
    ax.axhline(0, color=MUTED, linewidth=0.9)
    example_rating = 8
    ax.axvline(example_rating, color=MUTED, linewidth=0.9, linestyle=":")
    for visible, color, marker, linestyle in histories:
        mean_percentile = percentile(visible, visible).mean()
        relative = 100 * (percentile(possible_ratings, visible) - mean_percentile)
        ax.plot(possible_ratings, relative, color=color, marker=marker, linestyle=linestyle,
                linewidth=1.5, markersize=3.8, label=", ".join(map(str, visible)))
        example = relative[example_rating - 1]
        ax.plot(example_rating, example, color=color, marker=marker, markersize=6)
        ax.annotate(f"{example:+.0f} pts", (example_rating, example),
                    xytext=(0, 11 if example > 0 else -15), textcoords="offset points",
                    ha="center", color=color, fontsize=10, fontweight="bold")
    ax.set_xticks(possible_ratings)
    ax.set_ylim(-70, 65)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel("Rating out of 10", fontsize=9, color=INK)
    ax.set_ylabel("Preference relative to viewer's\naverage (percentile points)", fontsize=9, color=INK)
    ax.legend(title="Visible ratings", loc="upper left", fontsize=8.5, title_fontsize=8.5,
              frameon=False, labelcolor=INK)
    save_figure(fig, "viewer-rating-scale.pdf")


def draw_percent_bars(ax, fractions, colors):
    style_axes(ax)
    bars = ax.barh(np.arange(len(fractions)), fractions, color=colors, height=0.52)
    ax.bar_label(bars, labels=[f"{fraction:.1%}" for fraction in fractions],
                 padding=4, fontsize=9, color=INK)
    ax.set_xlim(0, 1.20)
    ax.set_xticks(np.linspace(0, 1, 5))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))


def plot_signal_evidence(results):
    fig, (coverage, weights) = plt.subplots(
        ncols=2, figsize=(6.8, 1.85), layout="constrained", sharey=True,
    )
    colors = [SCORE, TEXT, PEERS]
    draw_percent_bars(coverage, [results["signal_coverage"][label] for label in RANKING_SIGNALS]
                      + [results["any_coverage"]], colors + [MUTED])
    draw_percent_bars(weights, [results["blend_weights"][label] for label in RANKING_SIGNALS], colors)
    coverage.set_yticks(range(4), [*RANKING_SIGNALS, "Any enabled signal"])
    coverage.set_ylim(3.5, -0.5)
    coverage.set_title("Evidence on the public test", loc="left", fontsize=10, fontweight="bold", color=INK)
    coverage.set_xlabel("Share of held-out viewer–title pairs", fontsize=9, color=INK)
    weights.set_title("Weights learned on validation", loc="left", fontsize=10, fontweight="bold", color=INK)
    weights.set_xlabel("Share of the blend", fontsize=9, color=INK)
    weights.text(0, 3, "—", va="center", color=MUTED, fontsize=9)
    save_figure(fig, "signal-coverage-and-weights.pdf")


def plot_test_viewers(results):
    fig, (difference, comparison) = plt.subplots(
        ncols=2, figsize=(6.8, 2.15), width_ratios=(1.15, 1), layout="constrained",
    )
    style_axes(difference)
    difference.axvline(0, color=MUTED, linewidth=0.8)
    summary = results["public_test_viewers"]
    paired = summary.get("paired_differences", {})
    test_metrics = {name: row["Public test NDCG@10"] for name, row in results["metrics"].items()}
    baselines = ["All titles tied", METADATA, "MAL community score"]
    extent = 0.01
    for row, (baseline, color) in enumerate(zip(baselines, [SCORE, TEXT, PEERS])):
        mean = test_metrics["Personalized ranker"] - test_metrics[baseline]
        if baseline in paired:
            mean, low, high = (paired[baseline][key] for key in ("mean", "low", "high"))
            difference.plot([low, high], [row, row], color=color, marker="|", linewidth=1.4)
            extent = max(extent, abs(low), abs(high))
        difference.plot(mean, row, marker="o", color=color, markersize=5)
        difference.annotate(f"{mean:+.4f}", (mean, row), xytext=(0, 8),
                            textcoords="offset points", ha="center", color=color, fontsize=9)
        extent = max(extent, abs(mean))
    difference.set_xlim(-extent * 1.48, extent * 1.48)
    difference.set_ylim(len(baselines) - 0.5, -0.6)
    difference.set_yticks(range(len(baselines)), baselines)
    difference.xaxis.set_major_locator(MaxNLocator(5, symmetric=True))
    difference.xaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    difference.set_title("Mean gap to each baseline", loc="left", fontsize=10, fontweight="bold", color=INK)
    difference.set_xlabel("Personalized minus baseline NDCG@10", fontsize=9, color=INK)

    outcomes = summary["comparison_with_community"]
    viewers = sum(outcomes.values())
    labels = ["Higher", "Tied", "Lower"]
    draw_percent_bars(comparison, [outcomes[label] / viewers for label in labels], [SCORE, MUTED, PEERS])
    comparison.set_yticks(range(len(labels)), labels)
    comparison.set_ylim(2.5, -0.5)
    comparison.set_title("Head-to-head with MAL", loc="left", fontsize=10, fontweight="bold", color=INK)
    comparison.set_xlabel("Share of test viewers", fontsize=9, color=INK)
    save_figure(fig, "public-test-viewers.pdf")


def main():
    results = json.loads((REPORT / "results.json").read_text(encoding="utf-8"))
    write_values(results)
    plot_coefficients(results["score_coefficients"])
    plot_rating_scale()
    plot_signal_evidence(results)
    plot_test_viewers(results)


if __name__ == "__main__":
    main()

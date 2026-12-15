"""Regenerate the report figures and LaTeX results from the notebook's aggregate export."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parent / "report"
FIGURES = ROOT / "figures"
BLUE = "#245a81"
TEAL = "#16766d"
ORANGE = "#a8522b"
INK = "#233343"
MUTED = "#536577"
GRID = "#dce4eb"

MODELS = {
    "MAL score": "MAL community score",
    "Rating peers": "Shared-title peers",
    "Rating peers + MAL": "Shared-title peers + MAL",
    "Review scores, favorites + rating peers + MAL": "+ Review scores and favorites",
    "Add synopsis features": "+ Synopsis features",
    "Use reviews and synopses": "+ Review prose",
    "Add taste-profile peers": "+ Taste-profile peers",
    "Personalized only": "Personalized only (no MAL score)",
}

CONTROL_MODELS = {
    "Mean-only (all titles tied)": "Mean baseline (all titles tied)",
    "Assignment 1-style metadata ridge": "Assignment 1-style metadata ridge",
    "Synopsis TF-IDF/SVD ridge": "Synopsis TF-IDF/SVD ridge",
    "Synopsis MiniLM ridge": "Synopsis MiniLM ridge",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.2, "text.color": INK,
    "axes.labelcolor": INK, "axes.labelsize": 9.2, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": INK, "pdf.fonttype": 42,
    "savefig.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=0.14,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def pipeline(results):
    fig, ax = plt.subplots(figsize=(8.2, 7.55))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 14), ylim=(0.52, 14.12))
    ax.axis("off")
    validation_color = "#85541d"
    neutral_fill = "#f6f8fb"

    def panel_heading(y, heading):
        ax.text(0.15, y, heading, va="top", fontsize=12.7, fontweight="bold", color=INK)

    def card(x, y, width, height, title, detail, *,
             stroke=BLUE, fill="white", tag="", light=False):
        ax.add_patch(FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=0.018,rounding_size=0.15",
            linewidth=0.9, edgecolor=stroke, facecolor=fill, zorder=3,
        ))
        offset = 0.23
        if tag:
            ax.text(x + 0.19, y + height - offset, tag, va="top",
                    fontsize=7.8, fontweight="bold", color=stroke, zorder=4)
            offset = 0.55
        ax.text(x + 0.19, y + height - offset, title, va="top",
                fontsize=9.8, fontweight="bold", color="white" if light else INK, zorder=4)
        ax.text(x + 0.19, y + height - offset - 0.33, detail, va="top",
                fontsize=7.9, color="#e2edf5" if light else MUTED, zorder=4)

    def connect(*points, color=MUTED, dashed=False):
        style = (0, (3.2, 2.3)) if dashed else "-"
        if len(points) > 2:
            xs, ys = zip(*points[:-1])
            ax.plot(xs, ys, color=color, linewidth=1.05,
                    linestyle=style, solid_capstyle="round", zorder=1)
        ax.add_patch(FancyArrowPatch(
            points[-2], points[-1], arrowstyle="-|>", mutation_scale=9, linewidth=1.05,
            linestyle=style, color=color, shrinkA=0, shrinkB=2, zorder=2,
        ))

    def model_family(x, width, heading, rows, *, color, fill):
        bottom, top = 0.70, 6.47
        ax.add_patch(FancyBboxPatch(
            (x, bottom), width, top - bottom, boxstyle="round,pad=0.015,rounding_size=0.16",
            facecolor=fill, edgecolor=GRID, linewidth=0.8,
        ))
        ax.text(x + 0.20, top - 0.22, heading, va="top",
                fontsize=9.2, fontweight="bold", color=color)
        ax.plot([x + 0.20, x + width - 0.20], [5.91, 5.91], color=GRID, linewidth=0.8)
        for y, title, detail in rows:
            ax.text(x + 0.20, y, title, va="top", fontsize=9.1, fontweight="bold", color=INK)
            ax.text(x + 0.20, y - 0.32, detail, va="top", fontsize=7.9, color=MUTED, linespacing=1.27)

    counts = {row["Split"]: row for row in results["split_summary"]}
    train = counts["Training"]["Viewers assigned"]
    validation = counts["Validation"]["Eligible viewers"]
    tested = counts["Public test"]["Eligible viewers"]
    hidden = counts["Public test"]["Held-out ratings"]

    panel_heading(13.92, "A. Data, model selection, and test protocol")
    connect((3.52, 12.91), (3.91, 12.91))
    connect((8.54, 12.91), (8.98, 12.91))
    ax.plot([2.24, 11.43], [12.16, 12.16], color=MUTED, linewidth=1.05, zorder=1)
    ax.plot([11.43, 11.43], [12.44, 12.16], color=MUTED, linewidth=1.05, zorder=1)
    for x, color in [(2.24, BLUE), (6.81, validation_color), (11.43, TEAL)]:
        connect((x, 12.16), (x, 11.88), color=color)

    connect((4.33, 11.23), (4.60, 11.23), color=BLUE)
    connect((2.24, 10.59), (2.24, 10.04), color=BLUE)
    connect((6.81, 10.59), (6.81, 10.04), color=validation_color)
    connect((11.43, 10.59), (11.43, 10.32), (10.15, 10.32), (10.15, 10.04), color=TEAL)
    connect((11.43, 10.32), (12.58, 10.32), (12.58, 10.04), color=ORANGE, dashed=True)
    connect((4.40, 9.11), (4.40, 8.87), (5.77, 8.87), (5.77, 8.59), color=BLUE)
    connect((10.15, 9.11), (10.15, 8.88), (8.43, 8.88), (8.43, 8.59), color=TEAL)
    connect((9.49, 8.10), (10.05, 8.10), color=TEAL)
    connect((12.58, 9.11), (12.58, 8.59), color=ORANGE, dashed=True)

    card(0.15, 12.44, 3.37, 0.94, "MyAnimeList snapshot", "Anime, profiles, and reviews")
    card(3.91, 12.44, 4.63, 0.94, "Join and clean", "Match IDs, validate scores, clean text")
    card(8.98, 12.44, 4.77, 0.94, "Split by reviewer account", "Assign each account to one set")

    card(0.15, 10.59, 4.18, 1.29, "Build shared features", "Review scores, text vectors, peer pool",
         stroke=BLUE, fill="#edf4fa", tag=f"TRAINING   /   {train:,} reviewers")
    card(4.60, 10.59, 4.42, 1.29, "Select model settings", "Tune ridge, peer settings, and blend",
         stroke=validation_color, fill="#fcf4e6", tag=f"VALIDATION   /   {validation:,} evaluated")
    card(9.29, 10.59, 4.46, 1.29, "Hold out title groups", "Split each viewer's rating history",
         stroke=TEAL, fill="#ecf7f4", tag=f"PUBLIC TEST   /   {tested:,} evaluated")

    card(0.15, 9.11, 8.46, 0.93, "Fixed shared features and settings",
         "Training features, peer pool, and validation-selected parameters",
         stroke=BLUE, fill=neutral_fill)
    card(8.99, 9.11, 2.30, 0.93, "Visible ratings", "Fit viewer profile",
         stroke=TEAL, fill="#ecf7f4")
    card(11.56, 9.11, 2.19, 0.93, "Hidden ratings", f"{hidden:,} test labels",
         stroke=ORANGE, fill="#fbf0ea")
    card(4.63, 7.62, 4.86, 0.97, "Rank the same held-out titles", "Run each model below on these candidates",
         stroke=TEAL, fill="#ecf7f4")
    card(10.05, 7.62, 3.70, 0.97, "Measure NDCG@10", "Compare ranks with hidden ratings",
         stroke=INK, fill=INK, light=True)

    panel_heading(7.08, "B. Models compared on the public test set")
    model_family(0.15, 4.16, "REFERENCE BASELINES", [
        (5.68, "Mean-only", "All titles receive the same prediction."),
        (4.67, "MAL community score", "Order by the published title score."),
        (3.66, "Shared-title peers", "Predict from reviewers with similar\nratings on mutually rated titles."),
        (2.37, "Shared-title peers + MAL", "Combine peer predictions and the\npublished score."),
    ], color=MUTED, fill=neutral_fill)
    model_family(4.57, 4.18, "RIDGE FEATURE COMPARISONS", [
        (5.68, "Assignment 1-style metadata", "Genres, release year, and\nlog episode count."),
        (4.39, "Synopsis TF-IDF/SVD", "First 64 words → TF-IDF →\n32 lexical features."),
        (3.10, "Synopsis MiniLM/SVD", "Same words → frozen MiniLM →\n32 contextual features."),
    ], color=BLUE, fill="#edf4fa")
    model_family(9.01, 4.74, "REVIEW-BASED RANKERS", [
        (5.68, "Scores + favorites hybrid", "Ridge + shared-title peers + MAL."),
        (4.86, "+ Synopsis features", "Add synopsis TF-IDF/SVD to ridge."),
        (4.04, "+ Review prose", "Use joint review/synopsis features."),
        (3.22, "+ Taste-profile peers", "Add cosine matches between viewers."),
        (2.20, "Personalized only", "Score ridge, joint text fit, and taste peers.\nLearned blend with zero MAL weight."),
    ], color=TEAL, fill="#ecf7f4")
    ax.plot([9.21, 13.55], [2.50, 2.50], color="#badad4", linewidth=0.8)

    save(fig, "pipeline")


def learning(results):
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.3, 2.46), layout="constrained",
                                     gridspec_kw={"width_ratios": [1.12, 1]})
    effects = results["score_coefficients"]
    positions = np.arange(len(effects))
    values = list(effects.values())
    left.axvline(0, color=MUTED, linewidth=0.8)
    left.barh(positions, values, color=[TEAL if v >= 0 else ORANGE for v in values], height=0.56)
    left.set(yticks=positions, yticklabels=list(effects), xlabel="Change in predicted preference per SD")
    left.invert_yaxis()
    left.set_title("A. Demo score coefficients", loc="left", weight="bold", fontsize=10.5)

    weights = results["blend_weights"]
    positions = np.arange(len(weights))
    values = 100 * np.asarray(list(weights.values()))
    right.barh(positions, values, color=[BLUE, TEAL, "#6779a4"], height=0.55)
    for row, value in enumerate(values):
        right.text(value + 1.2, row, f"{value:.1f}%", va="center")
    right.set(yticks=positions, yticklabels=list(weights), xlim=(0, 55), xlabel="Share of ranking weight (%)")
    right.invert_yaxis()
    right.set_title("B. Blend fitted on validation viewers", loc="left", weight="bold", fontsize=10.5)
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=0.7)
        ax.tick_params(axis="y", length=0, pad=5)
    save(fig, "learning")


def performance(results):
    fig, ax = plt.subplots(figsize=(7.4, 2.50), layout="constrained")
    keys = ["MAL score", "Rating peers", "Rating peers + MAL", "Add taste-profile peers", "Personalized only"]
    labels = [MODELS[key] if key != "Add taste-profile peers" else "Hybrid with taste-profile peers" for key in keys]
    positions = np.arange(len(keys))
    scores = [results["comparison"][key]["Public test NDCG@10"] for key in keys]
    ax.axvline(scores[0], color=MUTED, linewidth=1, linestyle="--")
    ax.scatter(scores, positions, s=46, color=[ORANGE, BLUE, BLUE, BLUE, TEAL], zorder=2)
    for y, score in zip(positions, scores):
        ax.text(score + 0.0010, y, f"{score:.4f}", va="center", color=INK, fontsize=8.5)
    ax.set(yticks=positions, yticklabels=labels, xlim=(min(scores) - 0.005, max(scores) + 0.009),
           xlabel="Mean public test NDCG@10")
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(MultipleLocator(0.01))
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=6)
    save(fig, "performance")


def controlled_comparison(results):
    fig, ax = plt.subplots(figsize=(7.4, 2.1), layout="constrained")
    labels = list(CONTROL_MODELS.values())
    positions = np.arange(len(labels))
    scores = [results["comparison"][key]["Public test NDCG@10"] for key in CONTROL_MODELS]
    padding = max(0.003, (max(scores) - min(scores)) * 0.18)
    ax.axvline(scores[0], color=MUTED, linewidth=1, linestyle="--")
    ax.scatter(scores, positions, s=46, color=[ORANGE, BLUE, BLUE, TEAL], zorder=2)
    for y, score in zip(positions, scores):
        ax.text(score + 0.15 * padding, y, f"{score:.4f}", va="center", color=INK, fontsize=8.5)
    ax.set(yticks=positions, yticklabels=labels,
           xlim=(min(scores) - padding, max(scores) + 1.5 * padding),
           xlabel="Mean public test NDCG@10")
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=6)
    save(fig, "controlled-comparison")


def paired_changes(results):
    fig, ax = plt.subplots(figsize=(7.25, 2.15), layout="constrained")
    names = ("Review scores and favorites", "Synopsis text", "Review text with synopses", "Taste-profile peers")
    summary = [results["paired"][name] for name in names]
    y = np.arange(len(names))
    mean = 1000 * np.asarray([row["mean"] for row in summary])
    low = 1000 * np.asarray([row["lower"] for row in summary])
    high = 1000 * np.asarray([row["upper"] for row in summary])
    ax.axvline(0, color=MUTED, linewidth=0.9, linestyle="--")
    ax.errorbar(mean, y, xerr=np.vstack([mean - low, high - mean]), color=BLUE,
                fmt="o", markersize=4.5, elinewidth=1.4, capsize=3)
    ax.set(yticks=y, yticklabels=names, xlabel="Mean paired change in NDCG@10 (thousandths)")
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=6)
    save(fig, "paired-changes")


def write_latex(results):
    units = ("Validation NDCG@10", "Public test NDCG@10")
    row_end = chr(92) * 2
    rows = []
    for key, label in MODELS.items():
        values = " & ".join(f"{results['comparison'][key][column]:.4f}" for column in units)
        rows.append(f"{label} & {values} {row_end}")
    control_rows = []
    for key, label in CONTROL_MODELS.items():
        values = " & ".join(f"{results['comparison'][key][column]:.4f}" for column in units)
        control_rows.append(f"{label} & {values} {row_end}")
    split_rows = []
    for split in results["split_summary"]:
        counts = [split["Viewers assigned"], split["Eligible viewers"], split["Held-out ratings"]]
        formatted = " & ".join(f"{count:,}" if count is not None else "---" for count in counts)
        split_rows.append(f"{split['Split']} & {formatted} {row_end}")
    (ROOT / "results-table.tex").write_text(
        "\\newcommand{\\ResultRows}{%\n" + "\n".join(rows) + "\n}\n"
        "\\newcommand{\\SplitRows}{%\n" + "\n".join(split_rows) + "\n}\n"
        "\\newcommand{\\ControlRows}{%\n" + "\n".join(control_rows) + "\n}\n",
        encoding="utf-8",
    )

    model = results["personal_model"]
    macros = {
        "PersonalPenalty": f"{model['ridge_penalty']:g}",
        "PersonalMinHistory": str(model["min_history"]),
        "PeerMinOverlap": str(model["peer_min_overlap"]),
        "PeerOverlapShrink": f"{model['peer_overlap_shrink']:g}",
        "PeerEvidencePrior": f"{model['peer_evidence_prior']:g}",
    }
    for prefix, key in (("Only", "Personalized only"), ("Community", "MAL score")):
        macros[prefix + "Public"] = f"{results['comparison'][key][units[1]]:.4f}"
    for prefix, key in (
        ("MetadataEffect", "Metadata ridge vs mean"), ("EncoderEffect", "MiniLM vs TF-IDF"),
    ):
        values = results["paired"][key]
        for suffix, field in (("Mean", "mean"), ("Low", "lower"), ("High", "upper")):
            macros[prefix + suffix] = f"{values[field]:+.5f}"
    macros["MatchedSynopsisTitles"] = f"{results['matched_synopsis_titles']:,}"
    contents = "".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in macros.items())
    (ROOT / "result-values.tex").write_text(contents, encoding="utf-8")


def main():
    results = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    FIGURES.mkdir(exist_ok=True)
    pipeline(results)
    learning(results)
    performance(results)
    paired_changes(results)
    controlled_comparison(results)
    write_latex(results)


if __name__ == "__main__":
    main()

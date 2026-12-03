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


def pipeline():
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    ax.set(xlim=(0, 12.1), ylim=(-0.13, 4.65))
    ax.axis("off")

    def box(x, y, width, title, subtitle, *, fill="#f1f6fa", color=BLUE):
        ax.add_patch(FancyBboxPatch(
            (x, y - 0.43), width, 0.86, boxstyle="round,pad=0.035,rounding_size=0.08",
            facecolor=fill, edgecolor=color, linewidth=0.85,
        ))
        ax.text(x + width / 2, y + 0.12, title, ha="center", va="center",
                fontsize=7.6, fontweight="bold", color=INK)
        ax.text(x + width / 2, y - 0.16, subtitle, ha="center", va="center",
                fontsize=6.8, color=MUTED)

    def arrow(a, b, color=MUTED, style="-"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8,
                                    linewidth=0.9, color=color, linestyle=style))

    for x, label in [(0.05, "INPUTS"), (3.02, "FEATURES"), (6.13, "SIGNALS"), (9.83, "OUTPUTS")]:
        ax.text(x, 4.40, label, fontsize=7.6, weight="bold", color=MUTED)

    rows = (
        (3.68, "Review subscores", "Ratings from 1 to 10",
         "Title score means", "Six standardized scores", "Review-score fit", "Fitted to the viewer"),
        (2.59, "Reviews + synopses", "Cleaned per title",
         "Shared text space", "TF-IDF + 32 coordinates", "Text fit", "Fitted to the viewer"),
        (1.50, "Rating histories", "Reviews and MAL list",
         "Relative preferences", "Centered percentiles", "Similar reviewers", "Overlap and text profiles"),
    )
    for y, title, subtitle, feature, feature_sub, signal, signal_sub in rows:
        box(0.05, y, 2.53, title, subtitle)
        box(3.02, y, 2.65, feature, feature_sub)
        box(6.13, y, 2.82, signal, signal_sub, fill="#eaf5f3", color=TEAL)
        arrow((2.62, y), (2.97, y))
        arrow((5.71, y), (6.08, y))
    arrow((5.71, 2.34), (6.08, 1.80), color=TEAL)

    box(9.83, 2.59, 2.19, "Ranked anime", "Learned blend",
        fill="#eaf5f3", color=TEAL)
    for y, end in [(3.68, 2.79), (2.59, 2.59), (1.50, 2.39)]:
        arrow((8.99, y), (9.78, end), color=TEAL)

    box(6.13, 0.42, 2.82, "Community score", "MAL snapshot benchmark", fill="#fbf0ea", color=ORANGE)
    box(9.83, 0.42, 2.19, "Public test", "NDCG@10", fill="#fbf0ea", color=ORANGE)
    arrow((9.0, 0.42), (9.78, 0.42), color=ORANGE, style="--")
    arrow((10.93, 2.11), (10.93, 0.90), color=TEAL)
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
    pipeline()
    learning(results)
    performance(results)
    paired_changes(results)
    controlled_comparison(results)
    write_latex(results)


if __name__ == "__main__":
    main()

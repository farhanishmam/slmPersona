"""Draw the paper's Fig. 5 (population-mean bias by task) from notebook 25's saved outputs.

Reads only committed files from results/full_empty_a100_v6/:
  per_task/<condition>_<model>_per_task.csv  task means of the three biases
  ppi_summary.csv                             overall ESS gain for the legend

It performs no estimation; every plotted value comes from those CSVs.

Usage (from the repository root):
  python analysis/population_estimation/scripts/plot_fig5.py
  python analysis/population_estimation/scripts/plot_fig5.py --condition empty --model 4b

The default output is results/full_empty_a100_v6/fig5_paper_<condition>_<model>.pdf,
sized for one AAAI column (3.3 x 3.4 in) with 9pt text, with TrueType (Type 42) fonts.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results" / "full_empty_a100_v6"

# Short labels used in the paper. "Dominator neglect" is the repo's misspelled
# task label for denominator neglect.
SHORT_LABELS = {
    "Risk-benefit nonseparability": "Risk-benefit",
    "Absolute vs relative savings": "Abs./rel. savings",
    "Dominator neglect": "Denom. neglect",
    "Denominator neglect": "Denom. neglect",
    "Probability matching": "Prob. matching",
}

WIDTH_IN, HEIGHT_IN = 3.3, 3.4
TWIN_COLOR = "#1a1a1a"
LINE_COLOR = "#b3b3b3"
HUMAN_COLOR = "#7f7f7f"


def read_per_task(condition: str, model: str) -> list[dict]:
    path = RESULTS / "per_task" / f"{condition}_{model}_per_task.csv"
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 16:
        raise RuntimeError(f"{path}: expected 16 tasks, found {len(rows)}")
    for row in rows:
        for key in ("twins_only_bias_percent", "ppi_bias_percent", "humans_only_bias_percent"):
            row[key] = float(row[key])
    return rows


def read_ess(condition: str, model: str) -> float:
    path = RESULTS / "ppi_summary.csv"
    with path.open(newline="") as f:
        matches = [
            r for r in csv.DictReader(f)
            if r["condition"].lower() == condition and r["model_key"] == model
        ]
    if len(matches) != 1:
        raise RuntimeError(f"{path}: expected one row for {condition}/{model}, found {len(matches)}")
    return float(matches[0]["ess_gain"])


def plot(condition: str, model: str, out: Path) -> None:
    rows = sorted(read_per_task(condition, model), key=lambda r: r["twins_only_bias_percent"])
    ess = read_ess(condition, model)

    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 9,
        "axes.linewidth": 0.6,
    })
    fig, ax = plt.subplots(figsize=(WIDTH_IN, HEIGHT_IN))

    for y, row in enumerate(rows):
        twin, ppi, human = (row["twins_only_bias_percent"], row["ppi_bias_percent"],
                            row["humans_only_bias_percent"])
        ax.plot([ppi, twin], [y, y], color=LINE_COLOR, linewidth=0.8, zorder=1)
        ax.plot([human, human], [y - 0.32, y + 0.32], color=HUMAN_COLOR, linewidth=1.0, zorder=2)
        ax.scatter([ppi], [y], marker="D", s=11, facecolor="white", edgecolor=TWIN_COLOR,
                   linewidth=0.7, zorder=3)
        ax.scatter([twin], [y], marker="o", s=12, color=TWIN_COLOR, zorder=3)

    ax.set_yticks(range(len(rows)), [SHORT_LABELS.get(r["task"], r["task"]) for r in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    top = max(r["twins_only_bias_percent"] for r in rows)
    ax.set_xlim(0, max(85.0, top * 1.05))
    ax.set_xticks(range(0, int(ax.get_xlim()[1]) + 1, 20))
    ax.set_xlabel("Bias of item mean (% of true mean)")
    ax.tick_params(axis="y", length=0, pad=2)
    ax.tick_params(axis="x", length=2.5, width=0.6, pad=1.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    handles = [
        Line2D([], [], marker="o", linestyle="none", color=TWIN_COLOR, markersize=3.5,
               label="Twins only"),
        Line2D([], [], marker="D", linestyle="none", markerfacecolor="white",
               markeredgecolor=TWIN_COLOR, markersize=3.2, markeredgewidth=0.7,
               label="Twins + 100 humans"),
        Line2D([], [], marker="|", linestyle="none", color=HUMAN_COLOR, markersize=5,
               markeredgewidth=1.0, label="100 humans only"),
    ]
    legend = ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 0.13),
                       frameon=False, handletextpad=0.4, borderaxespad=0.2, labelspacing=0.3)
    legend.set_zorder(4)
    ax.text(0.99, 0.01, f"Effective sample size\ngain from twins: {ess:.2f}×",
            transform=ax.transAxes, ha="right", va="bottom", linespacing=1.1)

    fig.tight_layout(pad=0.2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Wrote {out} ({condition}, {model}; ESS gain {ess:.4f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--condition", default="full", choices=["full", "empty"])
    parser.add_argument("--model", default="8b", choices=["06b", "17b", "4b", "8b"])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or RESULTS / f"fig5_paper_{args.condition}_{args.model}.pdf"
    plot(args.condition, args.model, out)


if __name__ == "__main__":
    main()

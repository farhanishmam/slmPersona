"""Redraw Fig. 1(a) and Fig. 3(b) of the paper from the all-A100 results.

Neither figure's original plotting script exists, so this redraws only the
panel whose numbers changed and swaps it into the original PDF in place:
the old panel's text and the vector shapes inside its region are removed
(PyMuPDF redaction), and the new panel is placed at the same coordinates.
The other panel stays byte-identical in appearance. Geometry, colours and
type (Arial 9 pt) were measured from the originals.

    Fig. 1(a)  best Qwen3 twin per size, GPT-4.1-mini, population prior
               (Grounded 0.6B, Full 1.7B, Summary 4B, Full 8B; all A100)
    Fig. 3(b)  Full - Empty per task, A100 text campaign

    python analysis/paper_figures/scripts/redraw_fig1a_fig3b.py \
        --paper /path/to/paper/figures --out /path/to/output/folder
"""
from __future__ import annotations

import argparse
import io
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pymupdf  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
TEXT = ROOT / "methods/text_persona/results"
GROUND = ROOT / "methods/grounding/results"
SIZES = {"0.6B": "qwen3_06b", "1.7B": "qwen3_17b", "4B": "qwen3_4b", "8B": "qwen3_8b"}
GPT41MINI = 71.7123  # notebook 24 (evaluation/notebooks), released predictions under V6; outputs not in the repo
INK, GREY, BLUE, ORANGE = "#272727", "#7f7f7f", (0.0, 0.447, 0.698), (0.902, 0.624, 0.0)

plt.rcParams.update({"pdf.fonttype": 42, "font.family": "Arial", "font.size": 9, "hatch.linewidth": 0.6})


def mean_pct(path: pathlib.Path, col: str = "model_accuracy") -> float:
    return 100 * float(pd.read_csv(path)[col].mean())


def values() -> dict:
    full = pd.read_csv(TEXT / "full_text_a100/scoring_v6/all_models_full_vs_empty_v6_overall.csv").set_index("model_key")
    prior = pd.read_csv(ROOT / "evaluation/population_prior/results/population_prior_v1/population_prior_accuracy.csv")
    prior = prior.set_index("variant")
    tasks = pd.concat([pd.read_csv(TEXT / f"full_text_a100/scoring_v6/{k}/full_empty_task_summary.csv").assign(size=s)
                       for s, k in SIZES.items()])
    return {
        "grounded_06b": mean_pct(GROUND / "colab-a100-v2/qwen3-0.6b_rich_self_report_grounding_summary_colab-a100-v2"
                                 "/scoring_v6/participant_summary.csv"),
        "full_17b": 100 * float(full.at["qwen3_17b", "full_accuracy"]),
        "summary_4b": mean_pct(GROUND / "summary-a100-v3/qwen3-4b_persona_summary_zero_shot_percol-a100-v3"
                               "/scoring_v6/participant_summary.csv"),
        "full_8b": 100 * float(full.at["qwen3_8b", "full_accuracy"]),
        "gpt41mini": GPT41MINI,
        "prior": float(prior.at["median", "accuracy"]),
        "human": float(prior.at["median", "human"]),
        "tasks": tasks.pivot(index="task", columns="size", values="full_minus_empty_pp")[list(SIZES)],
    }


def canvas(w: float, h: float, x0: float = 0.0):
    """A figure w x h points whose data coordinates are PDF points (origin top-left, offset x0)."""
    fig = plt.figure(figsize=(w / 72, h / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x0, x0 + w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    return fig, ax


def fig1a(v: dict) -> bytes:
    """Panel (a) of the teaser, 283 x 151.2 pt at the original's top-left corner."""
    X = lambda acc: 73.4 + (acc - 55.0) * (206.0 / 30.0)  # 55..85 -> 73.4..279.4 pt
    top, bot = 43.2, 122.4
    rows = [50.9, 63.65, 76.45, 89.15, 101.95, 114.75]
    fig, ax = canvas(283.0, 151.2)
    ax.add_patch(Rectangle((73.4, top), 206.0, bot - top, facecolor="white", edgecolor="none"))
    ax.add_patch(Rectangle((X(59.17), top), X(v["prior"]) - X(59.17), bot - top, facecolor=(0.914,) * 3, edgecolor="none"))
    ax.add_patch(Rectangle((X(v["prior"]), top), X(v["human"]) - X(v["prior"]), bot - top,
                           facecolor=(0.867, 0.953, 0.871), edgecolor=(0.545, 0.812, 0.545), hatch="////", linewidth=0))
    ax.plot([73.4, 279.4], [95.6, 95.6], color="white", lw=1.2)
    ax.plot([X(59.17)] * 2, [top, bot], color=GREY, lw=0.8)
    ax.plot([X(v["human"])] * 2, [top, bot], color=GREY, lw=0.8)
    ax.plot([X(v["prior"])] * 2, [top, bot], color=GREY, lw=0.8, dashes=(3.0, 2.0))
    ax.plot([73.4, 279.4], [bot, bot], color=INK, lw=0.8, solid_capstyle="butt")
    for t in range(55, 90, 5):
        ax.plot([X(t)] * 2, [bot, bot + 3.0], color=INK, lw=0.8, solid_capstyle="butt")
        ax.text(X(t), 132.35, str(t), ha="center", va="center", color=INK)
    ax.text(176.4, 142.75, "Twin-2K-500 accuracy (%)", ha="center", va="center", color=INK)
    labels = ["0.6B  grounded", "1.7B  full text", "4B  summary", "8B  full text", "GPT-4.1-mini", "population prior"]
    for y, lab in zip(rows, labels):
        ax.text(69.4, y, lab, ha="right", va="center", color=INK)
    ax.text(69.4, 36.2, "Qwen3 twins", ha="right", va="center", color=INK, style="italic")
    ax.text((X(59.17) + X(v["prior"])) / 2, 36.4, "available without the person", ha="center", va="center", color=INK)
    mid = (X(v["prior"]) + X(v["human"])) / 2
    ax.text(mid, 27.5, "person", ha="center", va="center", color=INK)
    ax.text(mid, 36.3, "signal", ha="center", va="center", color=INK)
    for x, txt, anchor_y, ha in [(X(59.17) - 15.05, "uniform random", 51.3, "right"), (X(59.17) - 7.1, "59.17", 51.3, "right"),
                                 (X(v["human"]) + 7.15, "human retest", 109.0, "left"),
                                 (X(v["human"]) + 15.2, f"{v['human']:.2f}", 109.0, "left")]:
        ax.text(x, anchor_y, txt, rotation=90, rotation_mode="anchor", ha=ha, va="center", color=GREY)
    twins = [(v["grounded_06b"], "D", ORANGE, 5.5), (v["full_17b"], "o", BLUE, 6.5),
             (v["summary_4b"], "o", BLUE, 6.5), (v["full_8b"], "o", BLUE, 6.5)]
    for y, (acc, m, c, ms) in zip(rows, twins):
        ax.plot(X(acc), y, marker=m, ms=ms, mfc=c, mec="white", mew=0.6, ls="none")
        ax.text(X(acc) + ms / 2 + 3.0, y, f"{acc:.2f}", ha="left", va="center", color=INK)
    ax.plot(X(v["gpt41mini"]), rows[4], marker="o", ms=6.5, mfc="white", mec=GREY, mew=1.0, ls="none")
    ax.text(X(v["gpt41mini"]) - 6.25, rows[4], f"{v['gpt41mini']:.2f}", ha="right", va="center", color=INK)
    ax.add_patch(plt.Circle((X(v["prior"]), rows[5]), 3.45, facecolor="white", edgecolor=GREY, lw=1.0,
                            linestyle=(0, (1.6, 1.2)), zorder=3))
    ax.text(X(v["prior"]) - 7.2, rows[5], f"{v['prior']:.2f}", ha="right", va="center", color=INK)
    ax.text(1.4, 6.95, "(a)", ha="left", va="center", color=INK, weight="bold")
    ax.text(16.6, 6.95, "Where the score comes from", ha="left", va="center", color=INK)
    ax.plot(190.4, 11.4, marker="o", ms=6.0, mfc=BLUE, mec="white", mew=0.6, ls="none")
    ax.text(201.2, 11.45, "text", ha="left", va="center", color=INK)
    ax.plot(231.95, 11.45, marker="D", ms=5.0, mfc=ORANGE, mec="white", mew=0.6, ls="none")
    ax.text(242.7, 11.45, "reasoning", ha="left", va="center", color=INK)
    return save(fig)


def fig3b(v: dict) -> bytes:
    """Panel (b) of the robustness figure, x 272..502.2 pt, full height 241.2 pt."""
    x0, w, h = 272.0, 230.2, 241.2
    X = lambda d: 433.5 + d * 1.48167
    names = {"Absolute vs relative savings": "Abs. vs rel. savings", "Dominator neglect": "Denominator neglect",
             "Risk-benefit nonseparability": "Risk–benefit nonsep."}
    t = v["tasks"].sort_values("8B", ascending=False, kind="stable")
    y = {task: 8.6 + 12.375 * i for i, task in enumerate(t.index)}
    hi_pos = t["8B"].idxmax()
    lo_task, lo_size = t.stack().idxmin()
    fig, ax = canvas(w, h, x0)
    ax.add_patch(Rectangle((380.2, 2.4), 117.0, 210.3, facecolor="white", edgecolor="none"))
    for task in (hi_pos, lo_task):
        ax.add_patch(Rectangle((302.9, y[task] - 6.2), 194.3, 12.4, facecolor=(0.906,) * 3, edgecolor="none"))
    for task in t.index:
        ax.plot([380.2, 497.2], [y[task]] * 2, color=(0.891,) * 3, lw=0.6)
    ax.plot([X(0)] * 2, [2.4, 212.7], color=(0.353,) * 3, lw=0.8)
    for task, r in t.iterrows():
        ax.plot([X(r.min()), X(r.max())], [y[task]] * 2, color=(0.549,) * 3, lw=1.0, solid_capstyle="butt")
    style = {"8B": ((0.128, 0.204, 0.411), 7.75), "4B": ((0.128, 0.447, 0.713), 6.6),
             "1.7B": ((0.426, 0.68, 0.838), 5.5), "0.6B": ((0.786, 0.86, 0.937), 4.2)}
    edge = (0.122, 0.165, 0.225)
    for size in ["8B", "4B", "1.7B", "0.6B"]:
        c, ms = style[size]
        ax.plot([X(d) for d in t[size]], [y[k] for k in t.index], marker="o", ms=ms, mfc=c, mec=edge, mew=0.6, ls="none")
    for size, ly in zip(["0.6B", "1.7B", "4B", "8B"], [29.3, 40.2, 51.1, 62.05]):
        c, ms = style[size]
        ax.plot(466.6, ly, marker="o", ms=ms, mfc=c, mec=edge, mew=0.6, ls="none")
        ax.text(477.4, ly, size, ha="left", va="center", color="black")
    for task in t.index:
        bold = task in (hi_pos, lo_task)
        ax.text(376.2, y[task], names.get(task, task), ha="right", va="center", color="#1a1a1a",
                weight="bold" if bold else "normal")
    hv = t.at[hi_pos, "8B"]
    ax.text(X(hv) + 6.0, y[hi_pos], f"+{hv:.1f}", ha="left", va="center", color="#1a1a1a", weight="bold",
            bbox=dict(boxstyle="square,pad=0.15", facecolor=(0.906,) * 3, edgecolor="none"))
    lv = t.at[lo_task, lo_size]
    ax.text(X(lv) + 7.0, y[lo_task], f"−{abs(lv):.1f}", ha="left", va="center", color="#1a1a1a", weight="bold",
            bbox=dict(boxstyle="square,pad=0.15", facecolor=(0.906,) * 3, edgecolor="none"))
    ax.plot([380.2, 497.2], [212.7, 212.7], color=(0.603,) * 3, lw=0.6)
    for d, lab in [(-30, "−30"), (-15, "−15"), (0, "0"), (15, "+15"), (30, "+30")]:
        ax.plot([X(d)] * 2, [212.7, 215.7], color=(0.302,) * 3, lw=0.6)
        ax.text(X(d), 220.6, lab, ha="center", va="center", color="#4d4d4d")
    ax.text(438.65, 230.95, "Full − Empty per task (points)", ha="center", va="center", color="#1a1a1a")
    ax.text(275.2, 5.3, "(b)", ha="left", va="center", color="#1a1a1a", weight="bold", fontsize=10)
    return save(fig)


def save(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    return buf.getvalue()


def swap(original: pathlib.Path, panel: bytes, region: pymupdf.Rect, out: pathlib.Path) -> None:
    doc = pymupdf.open(original)
    page = doc[0]
    page.add_redact_annot(region, fill=False)
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                          graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
                          text=pymupdf.PDF_REDACT_TEXT_REMOVE)
    src = pymupdf.open("pdf", panel)
    page.show_pdf_page(region, src, 0)
    doc.save(out, garbage=4, deflate=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--paper", required=True, help="the paper's figures/ folder (originals are read, never written)")
    ap.add_argument("--out", required=True, help="folder for the redrawn PDFs")
    args = ap.parse_args()
    src, out = pathlib.Path(args.paper), pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    v = values()
    swap(src / "fig1_teaser.pdf", fig1a(v), pymupdf.Rect(0, 0, 283.0, 151.2), out / "fig1_teaser.pdf")
    swap(src / "fig3_robustness.pdf", fig3b(v), pymupdf.Rect(272.0, 0, 502.2, 241.2), out / "fig3_robustness.pdf")
    summary = {k: (round(x, 4) if isinstance(x, float) else None) for k, x in v.items() if k != "tasks"}
    summary["tasks_8b_order"] = list(v["tasks"].sort_values("8B", ascending=False, kind="stable").index)
    (out / "redraw_values.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

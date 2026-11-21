"""Paper figures for the personal-LoRA (weights) channel, in the draft's figure style.

Every LoRA and loss-check value is read from saved outputs; nothing is re-run:
  benchmark   outputs/lora-cross-model-analysis-001/tables/{condition_scores,contrasts,task_effects}.csv
  loss check  outputs/lora-loss-check-{06b-17b-20261119,4b-8b-20261118}/<model>/{summary,identity}.json
  floor       outputs/population-baseline-001/summary.json  (lookup, LoRA cohort; post hoc)
The only transcribed values are the existing channels' rows of Fig. 3a, copied from the
draft PDF (md_acja (2).pdf, Fig. 3a) for fig3a_with_weights.

Registered (final_protocol.json, frozen 2026-11-10): per model, own − stranger adapter
(primary) and own adapter − no adapter (secondary), pointwise 95% CIs. Everything else
drawn here is post hoc. The loss check was added after the 0.6B benchmark result was
seen; its design and reading rule were fixed before any loss-check outcome was computed.

Run:  /opt/anaconda3/bin/python3 scripts/make_lora_paper_figures.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "lora-paper-figures-20261120"
TABLES = ROOT / "outputs" / "lora-cross-model-analysis-001" / "tables"
LOSS_DIRS = {
    "0.6B": ROOT / "outputs" / "lora-loss-check-06b-17b-20261119" / "Qwen3-0.6B",
    "1.7B": ROOT / "outputs" / "lora-loss-check-06b-17b-20261119" / "Qwen3-1.7B",
    "4B": ROOT / "outputs" / "lora-loss-check-4b-8b-20261118" / "Qwen3-4B",
    "8B": ROOT / "outputs" / "lora-loss-check-4b-8b-20261118" / "Qwen3-8B",
}
BASELINE = ROOT / "outputs" / "population-baseline-001" / "summary.json"
SIZES = ["0.6B", "1.7B", "4B", "8B"]
# § marks the learning-rate confound: 0.6B trained at 2e-4, the other sizes at 4e-4.
SIZE_TICKS = ["0.6B§", "1.7B", "4B", "8B"]

# Draft palette (Okabe-Ito) plus bluish-green for weights, as in make_lora_figure_mockups.py.
TEXT, REASON, HIDDEN, WEIGHTS = "#0072B2", "#E69F00", "#CC79A7", "#009E73"
INK, INK2, MUTED, RULE, SURFACE = "#1f1f1f", "#555555", "#8a8a8a", "#c8c8c8", "#ffffff"
DIVERGING = LinearSegmentedColormap.from_list(
    "diverging", ["#B2182B", "#EF8A62", "#F2F1EE", "#67A9CF", "#2166AC"])

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": RULE,
    "axes.labelcolor": INK2,
    "axes.labelsize": 6.8,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "pdf.fonttype": 42,  # embed TrueType, no Type 3 fonts
    "ps.fonttype": 42,
    "hatch.linewidth": 0.6,
})

TASK_NAMES = {
    "Absolute vs relative savings": "Abs. vs rel. savings",
    "Dominator neglect": "Denominator neglect",  # the data's spelling
    "Risk-benefit nonseparability": "Risk–benefit nonsep.",
}


# --------------------------------------------------------------------------- data
def load():
    scores, contrasts, tasks = {}, {}, {}
    with open(TABLES / "condition_scores.csv") as f:
        for r in csv.DictReader(f):
            scores[(r["model"].removeprefix("Qwen3-"), r["condition"])] = (
                float(r["score"]), float(r["ci_low"]), float(r["ci_high"]))
    with open(TABLES / "contrasts.csv") as f:
        for r in csv.DictReader(f):
            contrasts[(r["model"].removeprefix("Qwen3-"), r["contrast"])] = (
                float(r["estimate"]), float(r["ci_low"]), float(r["ci_high"]))
    with open(TABLES / "task_effects.csv") as f:
        for r in csv.DictReader(f):
            if r["contrast"] == "P-S":
                # Mark every task with one scored field per person (n_fields == 1), where one person
                # moves the task mean by up to 0.5 points. The table's single_field flag is a
                # hand-picked subset of three of these ten tasks, so it is not used here.
                tasks[(r["model"].removeprefix("Qwen3-"), r["task"])] = (
                    float(r["estimate"]), int(r["n_fields"]) == 1)
    loss, own_loss = {}, {}
    for size, d in LOSS_DIRS.items():
        s = json.loads((d / "summary.json").read_text())
        ident = json.loads((d / "identity.json").read_text())
        assert s["model"] == f"Qwen/Qwen3-{size}" and s["n_participants"] == 200
        assert s["integrity_gate"]["passed"] and s["integrity_gate"]["n_failed"] == 0, size
        assert s["study"] == "lora-final-paper-holdout-n200-001"
        loss[size] = s
        own_loss[size] = np.array([ident["recorded_eval_loss"][p] for p in ident["pids"]], float)
    base = json.loads(BASELINE.read_text())["cohorts"]["lora-final"]["lookup"]
    return scores, contrasts, tasks, loss, own_loss, base["score"], base["human_retest_score"]


def check(scores, contrasts, loss, floor, retest):
    """Plotted values must match LORA_RESULTS_ALL_MODELS.md and the loss-check summaries."""
    documented = {
        "P-S": [0.15, 0.90, 0.63, 1.71], "P-E": [3.45, -1.44, -1.15, -0.55], "S-E": [3.29, -2.33, -1.79, -2.26]}
    for key, values in documented.items():
        for size, v in zip(SIZES, values):
            assert abs(contrasts[(size, key)][0] - v) < 0.006, (size, key)
    for size, v in zip(SIZES, [57.17, 61.42, 65.51, 65.23]):
        assert abs(scores[(size, "empty")][0] - v) < 0.006, size
    for size, v in zip(SIZES, [0.0146, 0.0407, 0.0723, 0.0562]):
        assert abs(loss[size]["primary"]["mean"] - v) < 5e-5, size
        assert loss[size]["primary"]["reading"] == "own_better", size
        sec = loss[size]["secondary"]
        # personal gap = generic gap + identity gap on the same clean examples
        assert abs(sec["personal_gap"]["mean"] - sec["generic_gap"]["mean"] - loss[size]["primary"]["mean"]) < 1e-9
    assert abs(floor - 75.17) < 0.006 and abs(retest - 82.03) < 0.006
    # Only 8B's registered primary interval excludes zero.
    assert [contrasts[(s, "P-S")][1] > 0 for s in SIZES] == [False, False, False, True]


# --------------------------------------------------------------------------- helpers
def tint(color, amount):
    r, g, b = to_rgb(color)
    return (1 - amount * (1 - r), 1 - amount * (1 - g), 1 - amount * (1 - b))


def signed(v, digits=1):
    s = f"{v:+.{digits}f}"
    if float(s) == 0:
        s = f"{0:.{digits}f}"
    return s.replace("-", "−")


def tidy(ax, grid_y=False):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2, width=0.6)
    if grid_y:
        ax.yaxis.grid(True, color="#ececec", lw=0.6, zorder=0)
        ax.set_axisbelow(True)


def errpoint(ax, x, mean, lo, hi, *, filled=True, color=WEIGHTS, ms=4.6, marker="o", horizontal=False):
    if horizontal:
        ax.plot([lo, hi], [x, x], color=color, lw=1.2, solid_capstyle="round", zorder=2)
        xy = (mean, x)
    else:
        ax.plot([x, x], [lo, hi], color=color, lw=1.2, solid_capstyle="round", zorder=2)
        xy = (x, mean)
    ax.plot(*xy, marker, ms=ms, mfc=color if filled else SURFACE, mec=SURFACE if filled else color,
            mew=0.8 if filled else 1.1, zorder=3)


def size_axis(ax):
    ax.set_xticks(range(4), SIZE_TICKS)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.55, 3.55)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=7.5, color=INK, pad=5)


def box(ax, x, y, w, h, *, edge=RULE, fill=SURFACE, lw=0.8, ls="-", r=1.0, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                linewidth=lw, edgecolor=edge, facecolor=fill, linestyle=ls, zorder=z))


def canvas(width_in, height_in):
    fig = plt.figure(figsize=(width_in, height_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100 * height_in / width_in)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- Fig. L1 (main)
def fig_identity(contrasts, loss):
    """(a) loss check, (b) registered primary, (c) registered secondary plus its decomposition."""
    fig = plt.figure(figsize=(7.0, 2.25))
    gs = fig.add_gridspec(1, 3, left=0.068, right=0.995, top=0.87, bottom=0.13, wspace=0.36)
    axa, axb = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    axc = fig.add_subplot(gs[2], sharey=axb)
    off = 0.15

    # (a) stranger − own loss on held-out support questions neither adapter trained on
    for i, size in enumerate(SIZES):
        p, d = loss[size]["primary"], loss[size]["secondary"]["registered_donor_clean"]
        errpoint(axa, i - off, p["mean"], *p["ci95"], filled=True)
        errpoint(axa, i + off, d["mean"], *d["ci95"], filled=False)
    axa.axhline(0, color=RULE, lw=0.8, zorder=1)
    axa.set_ylim(-0.022, 0.108)
    axa.set_yticks([0, 0.025, 0.05, 0.075, 0.1], ["0", "0.025", "0.050", "0.075", "0.100"])
    axa.set_ylabel("Stranger − own loss (nats/token)")
    axa.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=4.2, mfc=WEIGHTS, mec=SURFACE, label="10 strangers pooled"),
        Line2D([], [], marker="o", ls="", ms=4.2, mfc=SURFACE, mec=WEIGHTS, mew=1.1, label="registered donor only")],
        loc="upper left", frameon=False, fontsize=6, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.35)
    title(axa, "(a) Held-out support loss")

    # (b) own − stranger adapter, benchmark accuracy (registered primary)
    for i, size in enumerate(SIZES):
        m, lo, hi = contrasts[(size, "P-S")]
        errpoint(axb, i, m, lo, hi, filled=True)
        axb.text(i + 0.13, m, signed(m, 2), ha="left", va="center", fontsize=6, color=INK2)
    axb.axhline(0, color=RULE, lw=0.8, zorder=1)
    axb.set_ylabel("Own − stranger adapter (pp)")
    title(axb, "(b) Swap the adapter: accuracy")

    # (c) adapter − no adapter: own (registered secondary) and stranger (post hoc decomposition)
    for i, size in enumerate(SIZES):
        errpoint(axc, i - off, *contrasts[(size, "P-E")], filled=True)
        errpoint(axc, i + off, *contrasts[(size, "S-E")], filled=False)
    axc.axhline(0, color=RULE, lw=0.8, zorder=1)
    axc.set_ylabel("Adapter − no adapter (pp)")
    axc.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=4.2, mfc=WEIGHTS, mec=SURFACE, label="own adapter"),
        Line2D([], [], marker="o", ls="", ms=4.2, mfc=SURFACE, mec=WEIGHTS, mew=1.1, label="stranger's adapter")],
        loc="upper right", frameon=False, fontsize=6, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.35)
    title(axc, "(c) Against no adapter: accuracy")
    axb.set_ylim(-4.0, 4.6)
    axb.set_yticks([-4, -2, 0, 2, 4])
    plt.setp(axc.get_yticklabels(), visible=True)

    for ax in (axa, axb, axc):
        size_axis(ax)
        tidy(ax)
    save(fig, "fig_lora_identity")


# --------------------------------------------------------------------------- Fig. L2 (scores and population reference)
def fig_scores(scores, floor, retest):
    fig, ax = plt.subplots(figsize=(3.33, 1.85))
    fig.subplots_adjust(left=0.115, right=0.975, top=0.86, bottom=0.21)
    lo_x, hi_x = 54, 85
    for x, dx, ha, label in ((floor, -0.45, "right", f"population reference {floor:.2f}"),
                             (retest, 0.45, "left", f"human retest {retest:.2f}")):
        ax.axvline(x, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.text(x + dx, 3.42, label, rotation=90, ha=ha, va="top", fontsize=5.6, color=INK2)
    rows = {size: 3 - i for i, size in enumerate(SIZES)}
    style = [("empty", 0.24, dict(filled=False, color=INK2, marker="s", ms=4.0)),
             ("personal", 0.0, dict(filled=True)),
             ("shuffled", -0.24, dict(filled=False))]
    for size, y in rows.items():
        for cond, dy, kw in style:
            m, lo, hi = scores[(size, cond)]
            errpoint(ax, y + dy, m, lo, hi, horizontal=True, **kw)
    ax.set_yticks(list(rows.values()), SIZE_TICKS)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_ylim(-0.5, 4.0)
    ax.set_xlim(lo_x, hi_x)
    ax.set_xticks(range(55, 86, 5))
    ax.set_xlabel("Twin-2K-500 accuracy, LoRA cohort (%)")
    tidy(ax)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[
        Line2D([], [], marker="s", ls="", ms=3.8, mfc=SURFACE, mec=INK2, mew=1.1, label="no adapter"),
        Line2D([], [], marker="o", ls="", ms=4.2, mfc=WEIGHTS, mec=SURFACE, label="own adapter"),
        Line2D([], [], marker="o", ls="", ms=4.2, mfc=SURFACE, mec=WEIGHTS, mew=1.1, label="stranger's adapter")],
        loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=6,
        handletextpad=0.3, columnspacing=1.2, borderaxespad=0.1)
    save(fig, "fig_lora_scores")


# --------------------------------------------------------------------------- Fig. L3 (tasks, appendix)
def fig_tasks(contrasts, tasks):
    order = sorted({t for _, t in tasks}, key=lambda t: -tasks[("8B", t)][0])
    fig, ax = canvas(3.33, 3.62)
    top = 100 * 3.62 / 3.33
    cell_w, cell_h, gap = 13.2, 4.35, 0.55
    xs = [41.5 + i * (cell_w + 0.8) for i in range(4)]
    for x, label in zip(xs, SIZE_TICKS):
        ax.text(x + cell_w / 2, top - 3.0, label, ha="center", va="center", fontsize=6.8, color=INK)

    def row(y, label, values, *, bold=False):
        ax.text(39.8, y + cell_h / 2, label, ha="right", va="center", fontsize=6.2, color=INK,
                weight="bold" if bold else "normal")
        for x, v in zip(xs, values):
            fill = DIVERGING((max(min(v, 10), -10) + 10) / 20)
            box(ax, x, y, cell_w, cell_h, edge=fill, fill=fill, lw=0.4, r=0.5)
            ax.text(x + cell_w / 2, y + cell_h / 2, signed(v), ha="center", va="center", fontsize=5.9,
                    color="white" if abs(v) > 6 else INK)

    y = top - 6.0 - cell_h
    for t in order:
        single = tasks[("8B", t)][1]
        row(y, TASK_NAMES.get(t, t) + ("*" if single else ""), [tasks[(s, t)][0] for s in SIZES])
        y -= cell_h + gap
    y -= 1.6
    row(y, "All tasks", [contrasts[(s, "P-S")][0] for s in SIZES], bold=True)
    notes = ["Own − stranger adapter, points, n = 200; sorted by the 8B effect.",
             "Task rows are post hoc and descriptive. * One scored field per person.",
             "§ Learning rate 2e-4 (other sizes 4e-4)."]
    for k, note in enumerate(notes):
        ax.text(2.0, y - 3.4 - 3.1 * k, note, ha="left", va="center", fontsize=5.6, color=INK2)
    save(fig, "fig_lora_tasks")


# --------------------------------------------------------------------------- Fig. L4 (loss details, appendix)
def fig_loss_details(loss, own_loss):
    fig = plt.figure(figsize=(7.0, 2.2))
    gs = fig.add_gridspec(1, 3, left=0.068, right=0.99, top=0.87, bottom=0.17, wspace=0.42,
                          width_ratios=[1, 1.15, 0.9])
    axa, axb, axc = (fig.add_subplot(gs[i]) for i in range(3))
    rng = np.random.default_rng(42)

    # (a) loss level: own adapter per person (training-time eval_loss, reproduced by the gate)
    #     and no adapter, derived as mean own loss + mean(base − own) on the same 25 questions.
    for i, size in enumerate(SIZES):
        v = own_loss[size]
        axa.scatter(i - 0.12 + rng.uniform(-0.13, 0.13, v.size), v, s=1.6, color=tint(WEIGHTS, .45), lw=0,
                    zorder=2)
        axa.plot(i - 0.12, v.mean(), "o", ms=4.6, mfc=WEIGHTS, mec=SURFACE, mew=0.8, zorder=3)
        base = v.mean() + loss[size]["secondary"]["personal_gap_all"]["mean"]
        axa.plot(i + 0.2, base, "s", ms=4.0, mfc=SURFACE, mec=INK2, mew=1.1, zorder=3)
        axa.text(i + 0.33, base, f"{base:.2f}", ha="left", va="center", fontsize=5.8, color=INK2)
    axa.set_ylim(0, 5.3)
    axa.set_ylabel("Loss, 25 held-out questions (nats/token)")
    axa.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=4.2, mfc=WEIGHTS, mec=SURFACE, label="own adapter (dots: people)"),
        Line2D([], [], marker="s", ls="", ms=3.8, mfc=SURFACE, mec=INK2, mew=1.1, label="no adapter")],
        loc="center right", bbox_to_anchor=(1.0, 0.62), frameon=False, fontsize=6, handletextpad=0.3,
        borderaxespad=0.2, labelspacing=0.35)
    title(axa, "(a) Loss level")
    size_axis(axa)
    tidy(axa, grid_y=True)

    # (b) of the own adapter's loss gain over no adapter (clean questions), the part a stranger's
    #     adapter also gives versus the part specific to the person (rho_loss).
    for i, size in enumerate(SIZES):
        y = 3 - i
        rho = loss[size]["secondary"]["rho_loss"]["mean"] * 100
        axb.barh(y, 100 - rho, height=0.56, color=tint(WEIGHTS, .28), lw=0, zorder=2)
        axb.barh(y, rho, left=100 - rho, height=0.56, color=WEIGHTS, lw=0, zorder=2)
        axb.text(101.5, y, f"{rho:.1f}%", ha="left", va="center", fontsize=6, color=INK)
        gain = loss[size]["secondary"]["personal_gap"]["mean"]
        axb.text(2.0, y, f"gain {gain:.2f} nats", ha="left", va="center", fontsize=5.6, color=INK)
    axb.set_yticks([3, 2, 1, 0], SIZE_TICKS)
    axb.tick_params(axis="y", length=0, pad=3)
    axb.set_xlim(0, 112)
    axb.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    axb.set_ylim(-0.6, 3.6)
    axb.spines["left"].set_visible(False)
    axb.legend(handles=[Patch(color=tint(WEIGHTS, .28), label="base − stranger loss"),
                        Patch(color=WEIGHTS, label="stranger − own loss")],
               loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=2, frameon=False, fontsize=6,
               handlelength=1.0, handletextpad=0.35, columnspacing=0.9, borderaxespad=0.1)
    tidy(axb)
    title(axb, "(b) Share of the own adapter's loss gain")

    # (c) participant-average win rate over clean example–donor pairs; ties count as half a win
    for i, size in enumerate(SIZES):
        w = loss[size]["secondary"]["win_rate"]
        errpoint(axc, i, w["mean"] * 100, *(np.array(w["ci95"]) * 100), filled=True)
    axc.axhline(50, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
    axc.text(3.5, 50.5, "50% reference", ha="right", va="bottom", fontsize=5.8, color=INK2)
    axc.set_ylim(47, 63)
    axc.set_ylabel("Participant-average win rate (%)")
    title(axc, "(c) Win rate")
    size_axis(axc)
    tidy(axc)
    save(fig, "fig_lora_loss_details")


# --------------------------------------------------------------------------- Fig. 3a with weights rows
def fig3a_with_weights(contrasts):
    # Existing rows transcribed from the draft PDF's Fig. 3a (md_acja (2).pdf).
    rows = [
        ("Full − Empty", TEXT, [2.4, 3.0, -2.0, 0.8], ["+2.4", "+3.0", "−2.0", "+0.8"]),
        ("Grounded − Summary", REASON, [5.2, -2.5, -2.7, 0.5], ["+5.2†", "−2.5†", "−2.7†", "+0.5†"]),
        ("PSII − no injection", HIDDEN, [-2.9, -2.8, -9.3, -9.3], ["−2.9", "−2.8", "−9.3", "−9.3"]),
        ("Own − no vector", HIDDEN, [0.4, 1.0, 0.3, -0.9], ["+0.4‡", "+1.0", "+0.3", "−0.9"]),
        ("Own − stranger vector", HIDDEN, [0.1, -0.0, 0.0, 0.1], ["+0.1‡", "−0.0", "+0.0", "+0.1"]),
    ]
    for label, key in (("Own − no adapter", "P-E"), ("Own − stranger adapter", "P-S")):
        values = [contrasts[(s, key)][0] for s in SIZES]
        rows.append((label, WEIGHTS, values, [signed(v) + ("§" if s == "0.6B" else "") for s, v in zip(SIZES, values)]))

    fig, ax = canvas(3.45, 2.8)
    cell_w, cell_h, gap = 12.6, 7.0, 0.8
    xs = [42.5 + i * (cell_w + gap) for i in range(4)]
    for x, size in zip(xs, SIZES):
        ax.text(x + cell_w / 2, 77.6, size, ha="center", va="center", fontsize=7, color=INK)
    tops = [74.0 - i * (cell_h + gap) for i in range(5)]
    tops += [tops[-1] - (cell_h + gap) - 3.5 - i * (cell_h + gap) for i in range(2)]
    for (label, color, values, texts), top in zip(rows, tops):
        y = top - cell_h
        ax.text(39.0, y + cell_h / 2, label, ha="right", va="center", fontsize=6.6, color=INK)
        box(ax, 39.8, y, 1.4, cell_h, edge=color, fill=color, r=0.3)
        for x, value, text in zip(xs, values, texts):
            fill = DIVERGING((max(min(value, 10), -10) + 10) / 20)
            box(ax, x, y, cell_w, cell_h, edge=fill, fill=fill, lw=0.5, r=0.6)
            ax.text(x + cell_w / 2, y + cell_h / 2, text, ha="center", va="center", fontsize=6.5,
                    color="white" if abs(value) > 6 else INK)
    y_lo, y_hi = tops[6] - cell_h, tops[5]
    ax.plot([97.2, 98.0, 98.0, 97.2], [y_hi, y_hi, y_lo, y_lo], color=WEIGHTS, lw=0.9)
    ax.text(99.3, (y_lo + y_hi) / 2, "n = 200", rotation=90, ha="center", va="center", fontsize=5.8, color=INK2)
    for i, (name, color) in enumerate([("text", TEXT), ("reasoning", REASON), ("hidden states", HIDDEN),
                                       ("weights", WEIGHTS)]):
        x = 2 + i * 23.5
        box(ax, x, 9.0, 2.6, 2.6, edge=color, fill=color, r=0.4)
        ax.text(x + 3.6, 10.3, name, ha="left", va="center", fontsize=6.4, color=INK)
    ax.text(2, 5.4, "Points; † provisional; ‡ post-hoc; vector rows: selected α, all 2,058;",
            ha="left", va="center", fontsize=5.5, color=INK2)
    ax.text(2, 2.2, "adapter rows: LoRA cohort, n = 200; § learning rate 2e-4 (others 4e-4)",
            ha="left", va="center", fontsize=5.5, color=INK2)
    save(fig, "fig3a_with_weights")


if __name__ == "__main__":
    scores, contrasts, tasks, loss, own_loss, floor, retest = load()
    check(scores, contrasts, loss, floor, retest)
    fig_identity(contrasts, loss)
    fig_scores(scores, floor, retest)
    fig_tasks(contrasts, tasks)
    fig_loss_details(loss, own_loss)
    fig3a_with_weights(contrasts)
    print("Wrote", OUT)

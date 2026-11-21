"""Mockups of the LoRA additions to the paper's figures.

No LoRA results exist yet: every LoRA cell is an explicit placeholder.
Existing values are transcribed from the draft PDF (Figs. 1b, 3a, 4b; App. D).
Values marked "approx." were read off the draft figure, not recomputed.

Run:  /opt/anaconda3/bin/python3 scripts/make_lora_figure_mockups.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "paper-figure-mockups-20261111"

# Channel identity colors: the draft's three (Okabe-Ito) plus bluish-green for weights.
# Validated with the dataviz palette checker: passes; green/pink CVD dE 7.6 is in the
# legal-with-labels band, and every channel is direct-labeled.
TEXT, REASON, HIDDEN, WEIGHTS = "#0072B2", "#E69F00", "#CC79A7", "#009E73"
INK, INK2, MUTED, RULE, SURFACE = "#1f1f1f", "#555555", "#8a8a8a", "#c8c8c8", "#ffffff"
BANNER = "MOCKUP · LoRA values pending · not for submission"

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5,
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": RULE,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


def tint(color, amount):
    r, g, b = to_rgb(color)
    return (1 - amount * (1 - r), 1 - amount * (1 - g), 1 - amount * (1 - b))


def canvas(width_in, height_in):
    fig = plt.figure(figsize=(width_in, height_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100 * height_in / width_in)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, *, edge=RULE, fill=SURFACE, lw=0.8, ls="-", r=1.0, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                linewidth=lw, edgecolor=edge, facecolor=fill, linestyle=ls, zorder=z))


def arrow(ax, p, q, color=MUTED, lw=0.8, ls="-"):
    ax.annotate("", xy=q, xytext=p, zorder=0,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=6))


def lines(ax, x, y_top, items, *, ha="left", step=2.6):
    """items: (text, size, color, weight) top to bottom."""
    for i, (s, size, color, weight) in enumerate(items):
        ax.text(x, y_top - i * step, s, ha=ha, va="center", fontsize=size, color=color, weight=weight)


def banner(fig):
    fig.text(0.995, 0.993, BANNER, ha="right", va="top", fontsize=5.5, color=MUTED, style="italic")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=220)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- Fig. 2
def fig2_protocol():
    fig, ax = canvas(7.0, 2.9)
    # Person and identity switch
    box(ax, 1, 15, 10, 13)
    lines(ax, 6, 25.5, [("Person $i$", 7.5, INK, "normal"), ("$x_i$", 9, INK, "normal"),
                        ("Waves 1–3", 6.5, INK2, "normal")], ha="center", step=4.1)
    box(ax, 14, 14, 13.5, 15)
    lines(ax, 15.3, 25.5, [(r"stranger $x_{\pi(i)}$", 6.8, INK, "normal"), (r"own $x_i$", 6.8, INK, "normal"),
                           (r"none $\emptyset$", 6.8, INK, "normal")], step=4.0)
    arrow(ax, (11, 21.5), (14, 21.5))

    # Channels; Weights is the new one
    x0, w = 31, 27
    channels = [
        ("Text", ["persona in prompt"], TEXT, 33.0, 7.0),
        ("Reasoning", ["4 reflections → route → step-by-step"], REASON, 24.5, 7.0),
        ("Hidden states", [r"$v_i$ at $\ell = 17$  ·  PSII"], HIDDEN, 16.0, 7.0),
        ("Weights", [r"personal LoRA adapter $\theta_i$ (rank 8, q/v)",
                     r"own $\theta_i$ · stranger $\theta_{\pi(i)}$ · none = base model"], WEIGHTS, 4.0, 9.5),
    ]
    for name, detail, color, y, h in channels:
        new = name == "Weights"
        box(ax, x0, y, w, h, edge=color, fill=tint(color, .12), lw=1.4 if new else 0.9, ls="--" if new else "-")
        lines(ax, x0 + 1.2, y + h - 2.0, [(name, 7.5, INK, "bold")] + [(d, 6.4, INK2, "normal") for d in detail],
              step=2.6)
        arrow(ax, (27.5, 21.5), (x0, y + h / 2), lw=0.7)
        if new:
            box(ax, x0 + w - 7.2, y + h - 3.3, 6.0, 2.5, edge=color, fill=color, r=1.0, z=2)
            ax.text(x0 + w - 4.2, y + h - 2.05, "NEW", ha="center", va="center", fontsize=6,
                    color="white", weight="bold", zorder=3)

    # Twin populations: full population and the LoRA cohort
    box(ax, 62, 16, 14, 24)
    lines(ax, 69, 35.5, [(r"$\hat{Y}$", 10, INK, "normal"), ("2,058 twins", 7.5, INK, "normal"),
                         ("text · reasoning", 6.3, INK2, "normal"), ("hidden states", 6.3, INK2, "normal")],
          ha="center", step=3.1)
    box(ax, 62, 4, 14, 9.5, edge=WEIGHTS, fill=tint(WEIGHTS, .12), lw=1.4, ls="--")
    lines(ax, 69, 11.2, [(r"$\hat{Y}$   200 twins", 7.5, INK, "normal"), ("LoRA cohort", 6.3, INK2, "normal"),
                         ("(subset of holdout)", 6.0, INK2, "normal")], ha="center", step=2.6)
    for _, _, _, y, h in channels[:3]:
        arrow(ax, (x0 + w, y + h / 2), (62, y + h / 2), lw=0.7)
    arrow(ax, (x0 + w, 8.75), (62, 8.75), color=WEIGHTS, lw=0.9)

    # Readouts, tagged by which populations they apply to
    readouts = [("PSS vs prior", True), (r"$\Delta_{\mathrm{id}}$, $\rho$", True),
                ("spread, DFS", False), ("PPI, 100 humans", False)]
    for i, (label, with_lora) in enumerate(readouts):
        y = 34.5 - 7.0 * i
        box(ax, 79.5, y, 20, 5.2)
        ax.text(80.7, y + 2.6, label, ha="left", va="center", fontsize=7, color=INK)
        tag, tag_color = ("+ weights", WEIGHTS) if with_lora else ("2,058 only", MUTED)
        ax.text(98.6, y + 2.6, tag, ha="right", va="center", fontsize=5.8, color=tag_color,
                weight="bold" if with_lora else "normal")
        arrow(ax, (76, min(max(y + 2.6, 17), 39)), (79.5, y + 2.6), lw=0.7)
    lines(ax, 79.5, 10.3, [("+ weights: also reported for the", 5.8, INK2, "normal"),
                           ("200-person LoRA cohort. PPI and", 5.8, INK2, "normal"),
                           ("spread need all 2,058 people.", 5.8, INK2, "normal")], step=2.2)
    banner(fig)
    save(fig, "fig2_protocol_with_weights")


# --------------------------------------------------------------------------- Fig. 3a
def fig3a_effects():
    rows = [
        ("Full − Empty", TEXT, [2.4, 3.0, -2.0, 0.8], ["+2.4", "+3.0", "−2.0", "+0.8"]),
        ("Grounded − Summary", REASON, [4.9, -2.3, -2.8, "pending"], ["+4.9†", "−2.3†", "−2.8†", "pending"]),
        ("PSII − Summary", HIDDEN, [-3.7, -8.2, -9.2, "pending"], ["−3.7†", "−8.2†", "−9.2†", "pending"]),
        ("Own − no vector", HIDDEN, ["na", "na", "na", -0.6], ["n/a", "n/a", "n/a", "−0.6"]),
        ("Own − stranger vector", HIDDEN, ["na", "na", "na", 0.0], ["n/a", "n/a", "n/a", "+0.0"]),
        ("Own adapter − no adapter", WEIGHTS, ["pending"] * 4, ["pending"] * 4),
        ("Own − stranger adapter", WEIGHTS, ["pending"] * 4, ["pending"] * 4),
    ]
    cmap = LinearSegmentedColormap.from_list(
        "diverging", ["#B2182B", "#EF8A62", "#F2F1EE", "#67A9CF", "#2166AC"])
    fig, ax = canvas(3.6, 2.85)
    cell_w, cell_h, gap = 12.5, 7.0, 0.8
    xs = [43 + i * (cell_w + gap) for i in range(4)]
    for x, size in zip(xs, ["0.6B", "1.7B", "4B", "8B"]):
        ax.text(x + cell_w / 2, 74.0, size, ha="center", va="center", fontsize=7, color=INK)
    tops = [71 - i * (cell_h + gap) for i in range(5)] + [71 - 5 * (cell_h + gap) - 3.5 - i * (cell_h + gap)
                                                          for i in range(2)]
    for (label, color, values, texts), top in zip(rows, tops):
        y = top - cell_h
        ax.text(39.5, y + cell_h / 2, label, ha="right", va="center", fontsize=6.8, color=INK)
        box(ax, 40.3, y, 1.4, cell_h, edge=color, fill=color, r=0.3)
        for x, value, text in zip(xs, values, texts):
            if value == "pending":
                box(ax, x, y, cell_w, cell_h, edge=MUTED, fill=SURFACE, lw=0.7, ls=(0, (2, 1.5)), r=0.6)
                ax.text(x + cell_w / 2, y + cell_h / 2, text, ha="center", va="center", fontsize=5.8,
                        color=MUTED, style="italic")
            elif value == "na":
                box(ax, x, y, cell_w, cell_h, edge="#e4e4e2", fill="#ebebe9", lw=0.5, r=0.6)
                ax.text(x + cell_w / 2, y + cell_h / 2, text, ha="center", va="center", fontsize=6.2, color=MUTED)
            else:
                fill = cmap((max(min(value, 10), -10) + 10) / 20)
                box(ax, x, y, cell_w, cell_h, edge=fill, fill=fill, lw=0.5, r=0.6)
                ax.text(x + cell_w / 2, y + cell_h / 2, text, ha="center", va="center", fontsize=6.6,
                        color="white" if abs(value) > 6 else INK)
    # n = 200 bracket for the weights rows
    y_lo, y_hi = tops[6] - cell_h, tops[5]
    ax.plot([96.6, 97.4, 97.4, 96.6], [y_hi, y_hi, y_lo, y_lo], color=WEIGHTS, lw=0.9)
    ax.text(98.6, (y_lo + y_hi) / 2, "n = 200", rotation=90, ha="center", va="center", fontsize=6,
            color=INK2)
    # Legend: channel identity
    for i, (name, color) in enumerate([("text", TEXT), ("reasoning", REASON), ("hidden states", HIDDEN),
                                       ("weights", WEIGHTS)]):
        x = 2 + i * 24
        box(ax, x, 8.2, 2.6, 2.6, edge=color, fill=color, r=0.4)
        ax.text(x + 3.6, 9.5, name, ha="left", va="center", fontsize=6.5, color=INK)
    ax.text(2, 4.0, "Points; † provisional; vector rows: 8B, α = 1; adapter rows: LoRA cohort, n = 200",
            ha="left", va="center", fontsize=5.6, color=INK2)
    banner(fig)
    save(fig, "fig3a_effects_with_lora_rows")


# --------------------------------------------------------------------------- Fig. 4b
def fig4b_identity():
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    fig.subplots_adjust(left=0.15, right=0.98, top=0.9, bottom=0.27)
    ax.axhspan(0.60, 1.05, color=tint(TEXT, .14), lw=0, zorder=0)
    ax.axhline(0.8, color=TEXT, lw=1.0, ls=(0, (4, 2)), zorder=1)
    ax.text(-0.45, 1.33, "text effect, 8B (approx.)", ha="left", va="bottom", fontsize=5.8, color=INK2)
    ax.axhline(0, color=RULE, lw=0.8, zorder=1)

    # Steering, Qwen3-8B: (label, mean, low, high, held-out-or-full?)  dev CIs approx. from draft
    steering = [("α=1\nall", .004, -.12, .13, True), ("α=2\ndev", .37, -.27, .98, False),
                ("α=4\ndev", .55, -.20, 1.28, False), ("α=4\nholdout", .008, -.23, .24, True)]
    for x, (_, mean, lo, hi, filled) in enumerate(steering):
        ax.plot([x, x], [lo, hi], color=HIDDEN, lw=1.3, solid_capstyle="round", zorder=2)
        ax.plot(x, mean, "o", ms=5, mfc=HIDDEN if filled else SURFACE, mec=SURFACE if filled else HIDDEN,
                mew=1.2, zorder=3)

    # LoRA slots: expected 95% CI half-width at n = 200 (+/-0.42 to +/-0.69), drawn at 0 for scale only
    lora_x = [4.8, 5.8, 6.8, 7.8]
    for x in lora_x:
        ax.plot([x, x], [-0.42, 0.42], color=tint(WEIGHTS, .35), lw=4.5, solid_capstyle="butt", zorder=1)
        ax.plot([x, x], [-0.69, 0.69], color=WEIGHTS, lw=0.9, ls=(0, (2, 1.6)), zorder=2)
        ax.text(x, -0.82, "pending", ha="center", va="top", fontsize=5.5, color=MUTED, style="italic")
    ax.text(6.3, 1.32, "expected 95% CI width at n = 200 (±0.4–0.7);\nwidth only, centred at 0 — not data",
            ha="center", va="top", fontsize=5.4, color=INK2)
    ax.axvline(3.9, color=RULE, lw=0.7, ls=(0, (1, 2)))

    ticks = list(range(4)) + lora_x
    ax.set_xticks(ticks, [s[0] for s in steering] + ["0.6B", "1.7B", "4B", "8B"], fontsize=6.2)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.tick_params(axis="y", labelsize=6.5, length=2)
    ax.set_xlim(-0.6, 8.4)
    ax.set_ylim(-1.0, 1.45)
    ax.set_ylabel("Own − stranger (pp)", fontsize=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(1.5, -0.25, "Steering, Qwen3-8B", transform=trans, ha="center", va="top", fontsize=6.5, color=INK)
    ax.text(6.3, -0.25, "LoRA: own − stranger adapter", transform=trans, ha="center", va="top", fontsize=6.5,
            color=INK)
    # Legend (two series, both direct-labelled by group)
    ax.plot([], [], "o", ms=4.5, mfc=HIDDEN, mec=SURFACE, label="vector, all / holdout")
    ax.plot([], [], "o", ms=4.5, mfc=SURFACE, mec=HIDDEN, label="vector, dev 200")
    ax.plot([], [], color=WEIGHTS, lw=0.9, ls=(0, (2, 1.6)), label="LoRA, n = 200 (pending)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.33), ncol=3, frameon=False, fontsize=5.6,
              handlelength=1.4, columnspacing=0.9, handletextpad=0.4)
    banner(fig)
    save(fig, "fig4b_identity_with_lora")


# --------------------------------------------------------------------------- Appendix: participant flow
def participant_flow():
    fig, ax = canvas(7.0, 3.3)
    steer_fill, lora_fill, excl_fill = tint(HIDDEN, .14), tint(WEIGHTS, .14), "#ededeb"

    def node(x, y, w, h, title, details, edge=RULE, fill=SURFACE, ls="-", lw=0.9):
        box(ax, x, y, w, h, edge=edge, fill=fill, ls=ls, lw=lw)
        lines(ax, x + w / 2, y + h - 2.1, [(title, 7.3, INK, "bold")] + [(d, 6.2, INK2, "normal") for d in details],
              ha="center", step=2.4)

    node(32, 39, 36, 7, "Twin-2K-500 · 2,058 people",
         ["Table 1: text, reasoning, PSII · vectors at α = 1"])
    node(3, 26.5, 31, 8, "Steering development · 200",
         ["Jay's layer-selection cohort", "choose block 17 and α (1, 2, 4)"], edge=HIDDEN, fill=steer_fill)
    node(52, 26.5, 36, 8, "Holdout · 1,858",
         ["everyone except the steering 200", "vectors at α = 4 replicated here"], edge=HIDDEN, fill=tint(HIDDEN, .06))
    node(37, 13.5, 30, 8, "LoRA pilots and tuning · 78",
         ["+6 also in the steering 200 = 84 excluded", "includes the 20-person LoRA sweep"],
         edge=MUTED, fill=excl_fill, ls=(0, (3, 2)))
    node(70, 13.5, 27, 8, "Eligible · 1,780", ["never used to tune anything", "2,058 − 200 − 78"])
    node(65, 1.5, 34, 8, "LoRA evaluation cohort · 200",
         ["first 200 by SHA-256(study:42:pid)", "own · stranger · no adapter × 4 sizes"],
         edge=WEIGHTS, fill=lora_fill, lw=1.3)
    arrow(ax, (45, 39), (18.5, 34.5))
    arrow(ax, (56, 39), (70, 34.5))
    arrow(ax, (64, 26.5), (52, 21.5))
    arrow(ax, (76, 26.5), (83.5, 21.5))
    arrow(ax, (83.5, 13.5), (82, 9.5), color=WEIGHTS, lw=1.0)

    # Other subsets named in the draft
    box(ax, 2, 1.5, 32, 21)
    lines(ax, 3.5, 20.0, [("Other subsets in the draft", 7.0, INK, "bold"),
                          ("• Trait probe: 1,825 (state why in caption)", 6.2, INK2, "normal"),
                          ("• PPI: 100 labeled respondents", 6.2, INK2, "normal"),
                          ("• Grounded cost pilot: 100", 6.2, INK2, "normal"),
                          ("• Risk positive control: synthetic,", 6.2, INK2, "normal"),
                          ("   no participants", 6.2, INK2, "normal")], step=2.9)
    # Legend
    for i, (name, edge, fill, ls) in enumerate([("steering", HIDDEN, steer_fill, "-"),
                                                ("LoRA", WEIGHTS, lora_fill, "-"),
                                                ("excluded from LoRA test", MUTED, excl_fill, (0, (3, 2)))]):
        y = 43.2 - i * 3.3
        box(ax, 2, y, 2.6, 2.6, edge=edge, fill=fill, ls=ls, r=0.4)
        ax.text(5.5, y + 1.3, name, ha="left", va="center", fontsize=6.2, color=INK)
    banner(fig)
    save(fig, "appendix_participant_flow")


if __name__ == "__main__":
    fig2_protocol()
    fig3a_effects()
    fig4b_identity()
    participant_flow()
    print("Wrote", OUT)

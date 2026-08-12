"""Auto-generate the pilot report for a graded run.

    python scripts/report.py --run-id <run_id> [--compare <run_id2>]

Writes results/{run_id}/report.md (+ per-person histogram and token-quartile
plots). --compare adds the cross-variant context-length section.
"""

import argparse
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ANCHORS = {"random (paper)": 59.17, "GPT-4.1-mini text (paper)": 71.72, "human retest (paper)": 81.72}

STATIC_DEVIATIONS = [
    "Per-question calls instead of Toubia's block-per-call JSON protocol.",
    "Minimal answer-format contract (option number / bare number) instead of their JSON schema.",
    "Matrix rows asked individually rather than as a full grid.",
    "Anchoring items: the unscored anchor question is asked in the same call and both answers "
    "are elicited; only the estimate is graded.",
    "Persona token counts use tiktoken cl100k_base (approximation of the Llama tokenizer).",
    "Pilot personas are a simple seeded random sample (no stratification variable was specified).",
]


def load(run_id: str):
    res = ROOT / "results" / run_id
    summary = json.loads((res / "summary.json").read_text())
    per_person = pd.read_csv(res / "per_person.csv", index_col=0)
    per_item = pd.read_csv(res / "per_item.csv", index_col=0)
    run_cfg = json.loads((ROOT / "runs" / run_id / "run_config.json").read_text())
    return summary, per_person, per_item, run_cfg


def token_quartile_table(per_person: pd.DataFrame, variant: str) -> pd.DataFrame:
    personas = pd.read_parquet(ROOT / "data" / "processed" / "personas.parquet").set_index("pid")
    tok_col = "tok_text" if variant == "persona_text" else "tok_summary"
    df = per_person.join(personas[[tok_col]], how="left")
    n_bins = min(4, df[tok_col].nunique())
    labels = ["Q1 (short)", "Q2", "Q3", "Q4 (long)"][:n_bins]
    df["quartile"] = pd.qcut(df[tok_col], n_bins, labels=labels, duplicates="drop")
    return df.groupby("quartile", observed=True).agg(
        n=("acc_dropped", "size"),
        mean_tokens=(tok_col, "mean"),
        acc_dropped=("acc_dropped", "mean"),
        parse_rate=("parse_rate", "mean"),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--compare", default=None, help="second run_id (other persona variant)")
    args = ap.parse_args()

    summary, per_person, per_item, run_cfg = load(args.run_id)
    res = ROOT / "results" / args.run_id
    variant = run_cfg["variant"]

    # ---- plots ----
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(per_person["acc_dropped"] * 100, bins=25, edgecolor="white")
    for label, v in ANCHORS.items():
        ax.axvline(v, ls="--", lw=1, alpha=0.7)
        ax.text(v, ax.get_ylim()[1] * 0.95, label, rotation=90, va="top", fontsize=7)
    ax.axvline(summary["headline_acc_dropped"], color="C1", lw=2)
    ax.set_xlabel("per-person accuracy (%, unparseable dropped)")
    ax.set_ylabel("personas")
    fig.tight_layout()
    fig.savefig(res / "per_person_hist.png", dpi=150)
    plt.close(fig)

    quart = token_quartile_table(per_person, variant)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(range(len(quart)), quart["acc_dropped"] * 100, marker="o")
    ax.set_xticks(range(len(quart)), quart.index.astype(str))
    ax.set_ylabel("accuracy (%)")
    ax.set_title(f"accuracy by persona token-length quartile ({variant})")
    fig.tight_layout()
    fig.savefig(res / "token_quartiles.png", dpi=150)
    plt.close(fig)

    # ---- markdown ----
    L: list[str] = []
    L.append(f"# Pilot report — `{args.run_id}`\n")
    L.append(f"Model `{run_cfg['model']}` · variant `{variant}` · backend `{run_cfg['backend']}` · "
             f"temp {run_cfg['temperature']} · max_new_tokens {run_cfg['max_new_tokens']} · "
             f"{summary['n_personas']} personas · {summary['n_calls']} calls\n")

    L.append("## 1. Headline accuracy vs anchors\n")
    L.append("| measure | accuracy |")
    L.append("|---|---|")
    L.append(f"| **this run — unparseable dropped (authors' protocol)** | **{summary['headline_acc_dropped']:.2f}%** |")
    L.append(f"| this run — unparseable scored worst-case | {summary['headline_acc_worstcase']:.2f}% |")
    L.append(f"| human retest, same pids & mask | {summary['retest_same_pids_same_mask']:.2f}% |")
    L.append(f"| seeded random, same pids & mask | {summary['random_same_pids_same_mask']:.2f}% |")
    for label, v in ANCHORS.items():
        L.append(f"| {label} | {v:.2f}% |")
    L.append("\n![per-person distribution](per_person_hist.png)\n")

    L.append("## 2. Parse failures\n")
    pr = summary["parse_rate"]
    L.append(f"Parse rate: **{pr:.1%}** — status counts: `{summary['parse_status_counts']}`.")
    if 1 - pr > 0.05:
        L.append("\n**⚠ FLAG: parse-failure rate exceeds 5% — format compliance is confounding the "
                 "accuracy numbers. Inspect `parsed.csv` before interpreting.**")
    L.append("\n| item class | parse rate |")
    L.append("|---|---|")
    for k, v in summary["by_item_class_parse_rate"].items():
        L.append(f"| {k} | {v:.1%} |")
    L.append("")

    L.append("## 3. Accuracy by task (17 tasks, authors' grouping)\n")
    L.append("| task | accuracy (dropped) |")
    L.append("|---|---|")
    for k, v in sorted(summary["by_task_acc_dropped"].items(), key=lambda kv: -kv[1]):
        L.append(f"| {k} | {v:.2f}% |")
    L.append("\n| item class | accuracy (dropped) |")
    L.append("|---|---|")
    for k, v in summary["by_item_class_acc_dropped"].items():
        L.append(f"| {k} | {v:.2f}% |")
    L.append("")

    L.append("## 4. Accuracy by persona token-length quartile\n")
    L.append(quart.assign(
        acc_dropped=(quart["acc_dropped"] * 100).round(2),
        parse_rate=(quart["parse_rate"] * 100).round(1),
        mean_tokens=quart["mean_tokens"].round(0).astype(int),
    ).to_markdown())
    L.append("\n![token quartiles](token_quartiles.png)\n")

    if args.compare:
        s2, pp2, _, cfg2 = load(args.compare)
        L.append("## 4b. Cross-variant comparison (context-length confound preview)\n")
        L.append("| run | variant | headline (dropped) | worst-case | parse rate |")
        L.append("|---|---|---|---|---|")
        for s, cfg in ((summary, run_cfg), (s2, cfg2)):
            L.append(f"| `{s['run_id']}` | {cfg['variant']} | {s['headline_acc_dropped']:.2f}% | "
                     f"{s['headline_acc_worstcase']:.2f}% | {s['parse_rate']:.1%} |")
        L.append("\nFrontier gap between variants was ~3.7 pts (71.72 text vs 68.02 summary). "
                 "If the 3B gap is much larger and text-variant accuracy falls with persona length "
                 "(section 4) while summary does not, that is the context-length effect.\n")

    L.append("## 5. Decision rule (pre-registered)\n")
    acc = summary["headline_acc_dropped"]
    if variant == "persona_text":
        if acc >= 63:
            verdict = "≥ 63% → meaningful signal above random: proceed to full 2,058 + model ladder."
        elif acc >= 59:
            verdict = "59–63% → inspect parse failures and item-type breakdown before concluding."
        else:
            verdict = "≈/below random with clean parsing → a real null at 3B; document as a finding."
        L.append(f"Text-variant accuracy is **{acc:.2f}%** → {verdict}\n")
    else:
        L.append(f"(Decision rule applies to the text variant; this run is `{variant}`.)\n")

    L.append("## 6. Deviations from the Toubia protocol\n")
    for d in STATIC_DEVIATIONS:
        L.append(f"- {d}")
    L.append(f"- Backend/decoding as configured: `{run_cfg['backend']}`, temperature 0, greedy.")
    L.append("")

    (res / "report.md").write_text("\n".join(L))
    print(f"wrote {res / 'report.md'}")


if __name__ == "__main__":
    main()

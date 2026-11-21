"""Distributional fidelity score (DFS) under the frozen v6 cohort (paper Appendix, Table "tab:dfs").

DFS = 1 - mean total-variation distance between a twin population's answer
distribution and the humans' Wave 1-3 distribution, over the categorical
(binary and ordinal) items, with integer bins minimum..maximum from the v6
specs. Out-of-range, non-integer, and unparseable replies are dropped from a
twin's distribution; the kept share is reported. An item with no parseable
reply counts TV = 1. Descriptive only, no uncertainty.

Built-in reference populations: the human retest, the population prior (every
person answers the item median), and the benchmark's released GPT-4.1-mini
predictions. Twin runs are passed as repeatable --field-scores label=path
pairs, where path is a run's scoring_v6/all_field_scores.csv.gz.

The paper's numbers (Summary = matched A100 rerun percol-a100-v3, PSII =
September full-population merged122 runs, Grounded = colab-a100-v2):

    python scripts/dfs.py --out results/paper_summary/dfs_v1 \
      --field-scores "Summary 0.6B=<...>/qwen3-0.6b_persona_summary_zero_shot_percol-a100-v3/scoring_v6/all_field_scores.csv.gz" \
      ... (1.7B, 4B, 8B) \
      --field-scores "PSII 0.6B=<...>/qwen3-0.6b_psii_demographic_twin2k-matrixfix-psii-20260909_merged122/scoring_v6/all_field_scores.csv.gz" \
      ... \
      --field-scores "Grounded 0.6B=results/colab-a100-v2/qwen3-0.6b_rich_self_report_grounding_summary_colab-a100-v2/scoring_v6/all_field_scores.csv.gz" \
      ...

giving human retest 0.976, prior 0.501, GPT-4.1-mini 0.718; Summary 0.370,
0.523, 0.515, 0.513; PSII 0.630, 0.628, 0.722, 0.658; Grounded 0.445, 0.647,
0.683, 0.741. The percol-a100-v3 field files match the SHA-256 digests in
methods/grounding/notebooks/26 (branch grounding-integration); the September
PSII and Summary field files are in the twin2k-slm results tree.
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import score_v6 as S  # noqa: E402


def categorical_items(people):
    cat = {}
    for p in people:
        for s in p.specs:
            c = s["column"]
            if c in cat or s["score_type"] not in ("binary", "ordinal"):
                continue
            lo, hi = float(s["minimum"]), float(s["maximum"])
            if lo == int(lo) and hi == int(hi) and hi > lo:
                cat[c] = (int(lo), int(hi))
    return cat


def dist(vals, lo, hi):
    a = np.asarray(vals, dtype=float)
    a = a[(a >= lo) & (a <= hi) & (a == np.round(a))]
    if a.size == 0:
        return None, 0
    h, _ = np.histogram(a, bins=np.arange(lo, hi + 2))
    return h / h.sum(), int(a.size)


def dfs(pred_by_pid, people, cat, human):
    tvs, total, kept = [], 0, 0
    for c, (lo, hi) in cat.items():
        if human[c] is None:
            continue
        vals = []
        for p in people:
            if c not in p.truth:
                continue
            total += 1
            d = pred_by_pid.get(p.pid) or pred_by_pid.get(str(p.pid)) or {}
            v = d.get(c)
            if v is not None and pd.notna(v):
                vals.append(float(v))
        q, n = dist(vals, lo, hi)
        kept += n
        tvs.append(1.0 if q is None else 0.5 * float(np.abs(q - human[c]).sum()))
    return 1 - float(np.mean(tvs)), kept / max(total, 1), len(tvs)


def from_field_scores(path):
    df = pd.read_csv(path, usecols=["pid", "column", "model_prediction"])
    out = {}
    for pid, g in df.groupby("pid"):
        out[str(pid)] = {c: v for c, v in zip(g["column"], g["model_prediction"]) if pd.notna(v)}
    return out


def gpt_predictions(people):
    import json

    mapping = json.load(open(ROOT / "data/raw/LLM_simulation_results/wave4_formatted_to_catalog_mapping.json"))
    llm = pd.read_csv(ROOT / "data/raw/LLM_simulation_results/GPT4.1-mini-simulation-llm-vs-human/responses_llm_imputed_formatted.csv")
    llm["TWIN_ID"] = pd.to_numeric(llm["TWIN_ID"], errors="coerce")
    llm = llm.set_index("TWIN_ID")
    col_map = {m["formatted_column"]: m["catalog_csv_column"] for m in mapping if m["formatted_column"] in llm.columns}
    out = {}
    for p in people:
        try:
            row = llm.loc[float(p.pid)]
        except (KeyError, TypeError):
            continue
        out[str(p.pid)] = {q: float(row[f]) for f, q in col_map.items() if pd.notna(row[f])}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--field-scores", action="append", default=[], metavar="LABEL=PATH",
                    help="a run's scoring_v6/all_field_scores.csv.gz, repeatable")
    ap.add_argument("--out", default=str(ROOT / "results" / "paper_summary" / "dfs_v1"))
    args = ap.parse_args()

    cohort = S.load_cohort()
    people = [cohort.people[p] for p in cohort.order]
    cat = categorical_items(people)
    truth_vals = {c: [] for c in cat}
    for p in people:
        for c, v in p.truth.items():
            if c in cat and v is not None and pd.notna(v):
                truth_vals[c].append(float(v))
    human = {c: dist(v, *cat[c])[0] for c, v in truth_vals.items()}

    med = {c: float(np.median(v)) for c, v in truth_vals.items()}
    preds = {
        "human retest": {p.pid: {c: v for c, v in p.retest.items() if v is not None and pd.notna(v)} for p in people},
        "population prior": {p.pid: med for p in people},
        "GPT-4.1-mini": gpt_predictions(people),
    }
    for spec in args.field_scores:
        label, _, path = spec.partition("=")
        preds[label] = from_field_scores(pathlib.Path(path))

    rows = []
    for name, pr in preds.items():
        score, parsed, n_items = dfs(pr, people, cat, human)
        rows.append({"population": name, "dfs": round(score, 4),
                     "parsed_share": round(parsed, 4), "categorical_items": n_items})
        print(f"{name}: DFS={score:.3f} parsed_share={parsed:.3f}")

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "dfs.csv", index=False)
    print(f"wrote {out / 'dfs.csv'}")


if __name__ == "__main__":
    main()

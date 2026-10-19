"""Parse raw model outputs and grade a run with the gate-validated metric.

Parsing is three-way per item: parsed / out-of-range / no-number — the latter
two are 'unparseable' and NEVER silently collapsed into wrong. Two headlines:

    acc_dropped   unparseable cells dropped (mirrors the authors' protocol —
                  their published numbers condition on LLM answers present)
    acc_worstcase unparseable cells scored as maximally wrong (deviation 1.0)

These are the LEGACY numbers. The team-standard score is Jay's frozen v6
protocol (src/score_v6.py); grade_run computes it too and stores it under
summary["v6"] plus results/{run_id}/scoring_v6/. Report v6 numbers in any
table that sits next to the team's results.

Usage: python -m src.grade --run-id <run_id>
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src import metric

ROOT = pathlib.Path(__file__).resolve().parents[1]
CSV_DIR = ROOT / "data" / "raw" / "LLM_simulation_results" / "GPT4.1-mini-simulation-llm-vs-human"

NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")

# Chain-of-thought runs end with "Response: <answer>" (grounded conditions);
# "Response 1/2:" anchors are handled separately, so exclude a digit after the word.
RESP_RE = re.compile(r"response\s*[:\-]", re.IGNORECASE)


def _first_number(text: str) -> float | None:
    m = NUM_RE.search(text)
    if not m:
        return None
    return float(m.group().replace(",", ""))


def _final_answer_segment(text: str) -> str:
    """For CoT outputs, reduce to what follows the LAST "Response:" marker so
    numbers inside the reasoning steps can never be graded. No marker -> the
    text unchanged (zero-shot outputs grade exactly as before)."""
    last = None
    for last in RESP_RE.finditer(text):
        pass
    return text[last.end():] if last else text


def parse_output(raw: str, item) -> tuple[float | None, str]:
    """-> (value, status) with status in {'parsed', 'out_of_range', 'no_number'}.

    `item` is a row from items.parquet. For anchoring items the graded value is
    the second answer (the numeric estimate); falls back to the last number in
    the reply if the two-line format was not followed.
    """
    text = (raw or "").strip()
    is_anchor = item.context_text == item.context_text and item.context_text is not None  # NaN-safe

    if is_anchor:
        m = re.search(r"(?:answer|response)\s*2\s*[:\-]\s*(-?\d[\d,]*(?:\.\d+)?)", text, re.IGNORECASE)
        if m:
            value = float(m.group(1).replace(",", ""))
        else:
            nums = NUM_RE.findall(text)
            if not nums:
                return None, "no_number"
            value = float(nums[-1].replace(",", ""))
        if value < 0:
            return None, "out_of_range"
        return value, "parsed"

    value = _first_number(_final_answer_segment(text))
    if value is None:
        return None, "no_number"

    if item.kind in ("mc", "matrix"):
        if value != int(value) or not (item.prompt_min <= value <= item.prompt_max):
            return None, "out_of_range"
        return float(value), "parsed"

    # bounded numeric (sliders, sunk cost)
    lo, hi = item.prompt_min, item.prompt_max
    if lo == lo and hi == hi and lo is not None:  # NaN-safe bounds check
        if not (lo <= value <= hi):
            return None, "out_of_range"
    return value, "parsed"


# ---------------------------------------------------------------------------


def load_run(run_id: str) -> pd.DataFrame:
    rows, n_bad = [], 0
    with open(ROOT / "runs" / run_id / "raw.jsonl") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                n_bad += 1  # torn line from an interrupted write; the resumed run re-queried it
    if n_bad:
        print(f"warning: skipped {n_bad} malformed line(s) in raw.jsonl", file=sys.stderr)
    return pd.DataFrame(rows)


def grade_run(run_id: str) -> dict:
    run_cfg = json.loads((ROOT / "runs" / run_id / "run_config.json").read_text())
    if str(run_cfg.get("elicitation", "")).startswith("v6"):
        # Jay's per-question elicitation has no per-column legacy score; v6 only.
        summary = {"run_id": run_id, "elicitation": run_cfg["elicitation"], "v6": _v6_headline(run_id)}
        out = ROOT / "results" / run_id
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary
    items = pd.read_parquet(ROOT / "data" / "processed" / "items.parquet").set_index("item_id", drop=False)
    raw = load_run(run_id)

    parsed = []
    for r in raw.itertuples():
        item = items.loc[r.item_id]
        value, status = parse_output(r.raw_output, item)
        parsed.append({"pid": r.pid, "item_id": r.item_id, "value": value, "status": status})
    parsed = pd.DataFrame(parsed)

    # predictions in formatted-column space (uppercase, like the metric expects)
    pred = parsed.pivot(index="pid", columns="item_id", values="value")
    pred.columns = [c.upper() for c in pred.columns]
    pred.index.name = "TWIN_ID"

    truth = metric.load_formatted_csv(CSV_DIR / "responses_wave1_3_formatted.csv")
    wave4 = metric.load_formatted_csv(CSV_DIR / "responses_wave4_formatted.csv")
    thresholds = metric.decile_thresholds(truth)
    truth, wave4, pred = (metric.apply_decile_transform(df, thresholds) for df in (truth, wave4, pred))

    truth = truth.loc[truth.index.isin(pred.index)]
    wave4 = wave4.loc[wave4.index.isin(pred.index)]

    # (a) authors' protocol: cell counts only when present in all three frames
    truth_m, wave4_m, pred_m = metric.mask_to_common(truth, wave4, pred)
    dev_dropped = metric.per_item_deviation(pred_m, truth_m)
    acc_dropped = metric.per_person_accuracy(dev_dropped)
    retest_local = metric.per_person_accuracy(metric.per_item_deviation(wave4_m, truth_m))
    rand = metric.random_baseline(truth_m, seed=42)
    rand_m, _ = metric.mask_to_common(rand, truth_m)
    rand_local = metric.per_person_accuracy(metric.per_item_deviation(rand_m, truth_m))

    # (b) worst case: attempted-but-unparseable cells scored as deviation 1
    # (cells never attempted in this run are left out, so partial runs stay honest)
    truth_h, _ = metric.mask_to_common(truth, wave4)
    answered = truth_h.notna()  # pid answered in waves 1-3 AND 4
    attempted = (
        parsed.assign(col=parsed.item_id.str.upper(), v=True)
        .pivot(index="pid", columns="col", values="v")
        .reindex(index=answered.index, columns=answered.columns)
        .fillna(False)
    )
    dev_worst = dev_dropped.reindex(index=answered.index, columns=answered.columns)
    dev_worst = dev_worst.where(~(answered & attempted & dev_worst.isna()), 1.0)
    acc_worst = metric.per_person_accuracy(dev_worst)

    # per-item stats
    per_item = (
        parsed.assign(ok=parsed.status.eq("parsed"))
        .groupby("item_id")
        .agg(n=("pid", "size"), parse_rate=("ok", "mean"))
        .join(items[["task", "item_class", "kind"]])
    )
    item_acc = (1 - dev_dropped).mean(axis=0)
    per_item["accuracy_dropped"] = per_item.index.to_series().str.upper().map(item_acc)

    per_person = pd.DataFrame(
        {
            "acc_dropped": acc_dropped,
            "acc_worstcase": acc_worst,
            "retest_same_mask": retest_local,
            "random_same_mask": rand_local,
            "n_answered": parsed.groupby("pid").size(),
            "parse_rate": parsed.assign(ok=parsed.status.eq("parsed")).groupby("pid")["ok"].mean(),
        }
    )

    task_acc = metric.respondent_task_accuracy(dev_dropped).mean(axis=0)

    summary = {
        "run_id": run_id,
        "n_personas": int(pred.shape[0]),
        "n_calls": int(len(parsed)),
        "parse_rate": float(parsed.status.eq("parsed").mean()),
        "parse_status_counts": parsed.status.value_counts().to_dict(),
        "headline_acc_dropped": float(acc_dropped.mean()) * 100,
        "headline_acc_worstcase": float(acc_worst.mean()) * 100,
        "retest_same_pids_same_mask": float(retest_local.mean()) * 100,
        "random_same_pids_same_mask": float(rand_local.mean()) * 100,
        "anchors": {"random": 59.17, "frontier_text": 71.72, "human_retest": 81.72},
        "by_task_acc_dropped": {k: round(float(v) * 100, 2) for k, v in task_acc.items()},
        "by_item_class_acc_dropped": {
            k: round(float(v) * 100, 2)
            for k, v in per_item.groupby("item_class")["accuracy_dropped"].mean().items()
        },
        "by_item_class_parse_rate": {
            k: round(float(v), 4) for k, v in per_item.groupby("item_class")["parse_rate"].mean().items()
        },
    }

    summary["v6"] = _v6_headline(run_id)

    out = ROOT / "results" / run_id
    out.mkdir(parents=True, exist_ok=True)
    per_item.to_csv(out / "per_item.csv")
    per_person.to_csv(out / "per_person.csv")
    parsed.to_csv(out / "parsed.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _v6_headline(run_id: str) -> dict:
    """Team-standard v6 score (writes results/{run_id}/scoring_v6/). A partial
    run or missing wave_split data skips it with a reason instead of failing
    the legacy grade."""
    from src import score_v6

    try:
        meta = score_v6.score_run(run_id)
    except FileNotFoundError as e:
        return {"skipped": str(e)}
    except score_v6.CoverageError as e:
        return {"skipped": f"{e}. Score explicitly: python -m src.score_v6 --run-id {run_id} --allow-missing"}
    ci = meta["bootstrap_ci"]
    return {
        "scoring_version": meta["scoring_version"],
        "model_accuracy": 100 * meta["mean_model_accuracy"],
        "model_ci95": [100 * x for x in ci["model_accuracy_ci95"]],
        "human_accuracy": 100 * meta["mean_human_accuracy"],
        "human_relative": 100 * meta["human_relative_accuracy"],
        "zero_credit_fields": meta["coverage"]["zero_credit_unconvertible_fields"],
        "n_participants": meta["n_participants"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    summary = grade_run(args.run_id)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

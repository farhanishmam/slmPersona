"""Build processed tables from data/raw into data/processed.

    personas.parquet  pid, persona_text, persona_summary, tok_text, tok_summary,
                      wave1_3_persona_text, tok_w13 (the last two need wave_split)
    items.parquet     one row per scored evaluation column (126)
    truth.parquet     pid x item_id -> wave1_3 answer (ground truth), wave4 answer (retest)
    pilot_pids.json   seeded random sample of pilot personas
    v6_requests.parquet  Jay's per-question requests: one row per (pid, request_order),
                      63 per participant, answers stripped (needs wave_split)

`persona_text` (full_persona) carries each participant's WAVE-4 answers to the
evaluated questions, so conditions must not read it (src/conditions.py blocks
it). `wave1_3_persona_text` is the team-standard persona input (Jay's Full).

Answer coding in the formatted CSVs (verified empirically against the catalog):
MC options and Matrix scale columns are 1-based positions; TE and Slider
answers are literal numeric values.

Usage: python -m src.data [--only v6]   (from the repo root)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import tiktoken

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src import metric

# Scored anchoring estimate -> the unscored anchor question that preceded it
# (which anchor a participant saw IS the between-subject condition).
ANCHOR_CONTEXT = {"Q164": "QID163", "Q166": "QID165", "Q168": "QID167", "Q170": "QID169"}

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
CSV_DIR = RAW / "LLM_simulation_results" / "GPT4.1-mini-simulation-llm-vs-human"

# tiktoken cl100k_base is an APPROXIMATION of the Llama tokenizer (gated on HF).
# Logged as a deviation; exact counts can be recomputed on the GPU box.
ENC = tiktoken.get_encoding("cl100k_base")


WAVE_SPLIT = RAW / "wave_split" / "chunks"


def build_personas() -> pd.DataFrame:
    chunks = sorted((RAW / "full_persona" / "chunks").glob("*.parquet"))
    df = pd.concat([pd.read_parquet(c) for c in chunks], ignore_index=True)
    df = df[["pid", "persona_text", "persona_summary"]].copy()
    df["pid"] = df["pid"].astype(int)
    df["tok_text"] = [len(t) for t in ENC.encode_batch(df["persona_text"].tolist())]
    df["tok_summary"] = [len(t) for t in ENC.encode_batch(df["persona_summary"].tolist())]
    w13 = sorted(WAVE_SPLIT.glob("*.parquet"))
    if w13:
        ws = pd.concat([pd.read_parquet(c, columns=["pid", "wave1_3_persona_text"]) for c in w13], ignore_index=True)
        ws["pid"] = ws["pid"].astype(int)
        df = df.merge(ws, on="pid", how="left", validate="one_to_one")
        df["tok_w13"] = [len(t) for t in ENC.encode_batch(df["wave1_3_persona_text"].fillna("").tolist())]
    else:
        print("wave_split not fetched: personas.parquet has no wave1_3_persona_text")
    return df.sort_values("pid").reset_index(drop=True)


def build_v6_requests() -> pd.DataFrame:
    """Jay's request plan: each participant's scorable questions in his
    request_order (src/v6_core.flatten_scorable_questions over
    wave4_Q_wave1_3_A). Answers are stripped, so no truth reaches the model
    container; src/score_v6.py re-derives truth from wave_split."""
    from src import prompts_v6, score_v6, v6_core

    cohort = score_v6.load_cohort(str(WAVE_SPLIT))
    rows = []
    for pid in cohort.order:
        for order, item in enumerate(cohort.people[pid].items):
            q = item["question"]
            rows.append({
                "pid": int(pid),
                "request_order": order,
                "qid": q.get("QuestionID"),
                "question_type": q.get("QuestionType"),
                "task_id": v6_core.twin2k_task_for_item(item),
                "block_index": int(item["block_index"]),
                "question_index": int(item["question_index"]),
                "context_text": item.get("context_text", ""),
                "question_json": json.dumps(prompts_v6.remove_answers(q), ensure_ascii=False),
                "max_tokens": prompts_v6.max_tokens_for(q),
            })
    return pd.DataFrame(rows)


def _catalog_entry(catalog: list[dict], qid: str, csv_col: str) -> dict:
    """Pick the catalog entry for qid whose csv_columns contains csv_col
    (some QIDs are reused across blocks with different types)."""
    candidates = [q for q in catalog if q["QuestionID"] == qid]
    for q in candidates:
        if csv_col in (q.get("csv_columns") or []):
            return q
    if len(candidates) == 1:
        return candidates[0]
    raise KeyError(f"no catalog entry for {qid} / {csv_col}")


def build_items() -> pd.DataFrame:
    catalog = json.load(open(RAW / "question_catalog_and_human_response_csv" / "question_catalog.json"))
    mapping = json.load(open(RAW / "LLM_simulation_results" / "wave4_formatted_to_catalog_mapping.json"))

    rows = []
    for m in mapping:
        fc, qid, csv_col = m["formatted_column"], m["QuestionID"], m["catalog_csv_column"]
        fc_upper = fc.upper()
        if fc_upper not in metric.COLUMN_MINMAX:
            continue  # not a scored column
        q = _catalog_entry(catalog, qid, csv_col)
        qtype, selector = q["QuestionType"], (q.get("Settings") or {}).get("Selector", "")

        question_text = (q.get("QuestionText") or "").strip()
        sub_text = None
        options = None
        if qtype == "MC":
            options = q["Options"]
            kind = "mc"
        elif qtype == "Matrix":
            options = q["Columns"]
            kind = "matrix"
            suffix = csv_col[len(qid) + 1 :]  # e.g. QID287_10 -> "10"
            row_labels = q.get("Rows") or []   # NB: not `rows` — that is the output accumulator
            rows_id = q.get("RowsID") or []
            if suffix in rows_id:
                sub_text = row_labels[rows_id.index(suffix)]
            elif suffix.isdigit() and 1 <= int(suffix) <= len(row_labels):
                # Some catalog entries carry Rows but no RowsID (Linda,
                # non-separability, prob-matching). The CSV suffix is then the
                # 1-based row position — verified against the authors' own
                # persona_text rendering, which numbers rows in Rows order.
                # Without this fallback the row label is dropped and every
                # sub-item of the question is asked identically.
                sub_text = row_labels[int(suffix) - 1]
        elif qtype == "Slider":
            kind = "numeric"
            rng = q.get("Range") or {}
            statements = q.get("Statements") or []
            ids = q.get("StatementsID") or []
            suffix = csv_col[len(qid) + 1 :] if csv_col.startswith(qid + "_") else None
            if suffix and suffix in ids:
                sub_text = statements[ids.index(suffix)]
        elif qtype == "TE":
            kind = "numeric"
        else:
            raise ValueError(f"unexpected question type {qtype} for {fc}")

        mn, mx = metric.COLUMN_MINMAX[fc_upper]
        anchoring = fc_upper in ANCHOR_CONTEXT
        context_text = context_options = None
        if anchoring:
            # The anchoring manipulation lives in the unscored preceding
            # "more or fewer than X?" question — include it as in-prompt
            # context so the model sees the anchor its human saw.
            ctx = _catalog_entry(catalog, ANCHOR_CONTEXT[fc_upper], ANCHOR_CONTEXT[fc_upper])
            context_text = (ctx.get("QuestionText") or "").strip()
            context_options = ctx.get("Options")
        if kind in ("mc", "matrix"):
            n_opts = len(options)
            item_class = "discrete-choice" if n_opts == 2 else "rating-scale"
            prompt_min, prompt_max = 1, n_opts
        else:
            item_class = "numeric-estimate"
            if anchoring:
                prompt_min, prompt_max = None, None  # unbounded; scored on deciles
            elif qtype == "Slider":
                rng = q.get("Range") or {}
                prompt_min, prompt_max = rng.get("Min", mn), rng.get("Max", mx)
            else:
                prompt_min, prompt_max = mn, mx

        rows.append(
            {
                "item_id": fc,
                "qid": qid,
                "catalog_csv_column": csv_col,
                "task": metric.COL_TO_TASK[fc_upper],
                "kind": kind,
                "item_class": item_class,
                "question_text": question_text,
                "sub_text": sub_text,
                "options_json": json.dumps(options) if options else None,
                "prompt_min": prompt_min,
                "prompt_max": prompt_max,
                "score_min": mn,
                "score_max": mx,
                "anchoring_decile": anchoring,
                "context_text": context_text,
                "context_options_json": json.dumps(context_options) if context_options else None,
            }
        )
    return pd.DataFrame(rows)


def build_truth() -> pd.DataFrame:
    w13 = metric.load_formatted_csv(CSV_DIR / "responses_wave1_3_formatted.csv")
    w4 = metric.load_formatted_csv(CSV_DIR / "responses_wave4_formatted.csv")
    cols = [c for c in w13.columns if c in metric.COLUMN_MINMAX]
    upper_to_orig = {}  # keep original formatted_column casing as item_id
    for m in json.load(open(RAW / "LLM_simulation_results" / "wave4_formatted_to_catalog_mapping.json")):
        upper_to_orig[m["formatted_column"].upper()] = m["formatted_column"]

    long13 = w13[cols].reset_index().melt(id_vars="TWIN_ID", var_name="col", value_name="wave1_3")
    long4 = w4[cols].reset_index().melt(id_vars="TWIN_ID", var_name="col", value_name="wave4")
    truth = long13.merge(long4, on=["TWIN_ID", "col"], how="outer")
    truth["item_id"] = truth["col"].map(upper_to_orig)
    truth = truth.rename(columns={"TWIN_ID": "pid"})[["pid", "item_id", "wave1_3", "wave4"]]
    return truth


def build_pilot(personas: pd.DataFrame, n: int = 100, seed: int = 42) -> list[int]:
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(personas["pid"].to_numpy(), size=n, replace=False).tolist())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "v6"], default="all",
                    help="v6 = rebuild only v6_requests.parquet")
    args = ap.parse_args()
    PROCESSED.mkdir(parents=True, exist_ok=True)

    if sorted(WAVE_SPLIT.glob("*.parquet")):
        v6 = build_v6_requests()
        v6.to_parquet(PROCESSED / "v6_requests.parquet", index=False)
        print(f"v6 requests: {len(v6)} rows, {v6.pid.nunique()} pids -> v6_requests.parquet")
    else:
        print("wave_split not fetched: skipping v6_requests.parquet (run scripts/fetch_data.py)")
    if args.only == "v6":
        return

    personas = build_personas()
    personas.to_parquet(PROCESSED / "personas.parquet", index=False)
    print(f"personas: {len(personas)} rows -> personas.parquet")

    items = build_items()
    items.to_parquet(PROCESSED / "items.parquet", index=False)
    print(f"items: {len(items)} rows, {items['task'].nunique()} tasks -> items.parquet")

    truth = build_truth()
    truth.to_parquet(PROCESSED / "truth.parquet", index=False)
    print(f"truth: {len(truth)} rows -> truth.parquet")

    pilot = build_pilot(personas)
    (PROCESSED / "pilot_pids.json").write_text(json.dumps({"seed": 42, "n": len(pilot), "pids": pilot}))
    print(f"pilot: {len(pilot)} pids -> pilot_pids.json")


if __name__ == "__main__":
    main()

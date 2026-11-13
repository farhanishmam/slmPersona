"""Detailed CSV export for the two prompt-level methods.

Rebuilds every metric from each run's raw parsed.csv rather than reusing
summary.json, so the same computation is available at four granularities and
under BOTH scoring protocols:

    dropped    unparseable cells excluded (the authors' protocol; flattering
               to conditions whose parse rate is low)
    worstcase  attempted-but-unparseable cells scored as maximally wrong

Reporting both matters here: PSII's parse rate swings 93.6-99.1% across model
sizes, and the two protocols disagree about which size is best.

    python scripts/analysis/detailed_export.py        -> analysis/*.csv

Outputs
    method_runs.csv         one row per run, ~70 columns
    method_by_task.csv      run x 17 behavioural tasks
    method_by_item.csv      run x 122 scored items (+ item metadata)
    method_by_person.csv    run x respondent
    method_head_to_head.csv model size x task, all methods side by side
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT))
from src import metric  # noqa: E402

CSV_DIR = ROOT / "data" / "raw" / "LLM_simulation_results" / "GPT4.1-mini-simulation-llm-vs-human"
OUT = ROOT / "analysis"

METHOD = {
    "rich_self_report_grounding_summary": "grounded",
    "psii_demographic": "psii",
    "persona_summary_zero_shot": "zero_shot_reference",
}
METHOD_LABEL = {
    "grounded": "Rich self-report grounding (Park et al. 2411.10109)",
    "psii": "Parametric Social Identity Injection (Wang et al. 2603.16142)",
    "zero_shot_reference": "Persona-summary zero-shot (control)",
}
PARAM_B = {"0.6B": 0.6, "1.7B": 1.7, "4B": 4.0, "8B": 8.0}
ANCHORS = {"random_paper": 59.17, "frontier_text_paper": 71.72,
           "frontier_summary_paper": 68.02, "human_retest_paper": 81.72}


def ci(series: pd.Series) -> tuple[float, float]:
    """mean +- 1.96 SE over respondents (matches scripts/analysis/results_table.py)."""
    s = series.dropna()
    if len(s) < 2:
        return (np.nan, np.nan)
    half = 1.96 * s.std(ddof=1) / np.sqrt(len(s))
    return (float(s.mean() - half), float(s.mean() + half))


def discover_runs() -> list[dict]:
    runs = []
    for d in sorted((ROOT / "results").iterdir()):
        sp = d / "summary.json"
        cp = ROOT / "runs" / d.name / "run_config.json"
        if not sp.exists() or not cp.exists():
            continue
        cfg = json.loads(cp.read_text())
        cond = cfg.get("condition") or cfg.get("variant")
        if cond not in METHOD or "mock" in d.name or "smoke" in d.name:
            continue
        runs.append({"run_id": d.name, "cfg": cfg,
                     "summary": json.loads(sp.read_text()), "cond": cond})
    return runs


def frames(run_id: str, truth_d, wave4_d):
    """-> deviation frames for model / retest / random, both protocols."""
    parsed = pd.read_csv(ROOT / "results" / run_id / "parsed.csv")
    pred = parsed.pivot(index="pid", columns="item_id", values="value")
    pred.columns = [c.upper() for c in pred.columns]
    pred.index.name = "TWIN_ID"
    pred = metric.apply_decile_transform(pred, THRESHOLDS)

    truth_r = truth_d.loc[truth_d.index.isin(pred.index)]
    wave4_r = wave4_d.loc[wave4_d.index.isin(pred.index)]

    # (a) authors' protocol: a cell counts only when present in all three frames
    truth_m, wave4_m, pred_m = metric.mask_to_common(truth_r, wave4_r, pred)
    dev_drop = metric.per_item_deviation(pred_m, truth_m)
    dev_retest = metric.per_item_deviation(wave4_m, truth_m)
    rand = metric.random_baseline(truth_m, seed=42)
    rand_m, _ = metric.mask_to_common(rand, truth_m)
    dev_rand = metric.per_item_deviation(rand_m, truth_m)

    # (b) worst case: attempted-but-unparseable scored as deviation 1.0
    truth_h, _ = metric.mask_to_common(truth_r, wave4_r)
    answered = truth_h.notna()
    attempted = (parsed.assign(col=parsed.item_id.str.upper(), v=True)
                 .pivot(index="pid", columns="col", values="v")
                 .reindex(index=answered.index, columns=answered.columns)
                 .notna())
    dev_worst = dev_drop.reindex(index=answered.index, columns=answered.columns)
    dev_worst = dev_worst.where(~(answered & attempted & dev_worst.isna()), 1.0)

    return parsed, dev_drop, dev_worst, dev_retest, dev_rand


truth_raw = metric.load_formatted_csv(CSV_DIR / "responses_wave1_3_formatted.csv")
wave4_raw = metric.load_formatted_csv(CSV_DIR / "responses_wave4_formatted.csv")
THRESHOLDS = metric.decile_thresholds(truth_raw)
TRUTH_D = metric.apply_decile_transform(truth_raw, THRESHOLDS)
WAVE4_D = metric.apply_decile_transform(wave4_raw, THRESHOLDS)

ITEMS = pd.read_parquet(ROOT / "data" / "processed" / "items.parquet")
ITEMS["col"] = ITEMS.item_id.str.upper()
PERSONAS = pd.read_parquet(ROOT / "data" / "processed" / "personas.parquet").set_index("pid")
CFG_Y = {}
try:
    import yaml
    CFG_Y = yaml.safe_load(open(ROOT / "config.yaml"))
except Exception:
    pass


def run_row(r, parsed, dev_drop, dev_worst, dev_retest, dev_rand) -> dict:
    s, cfg = r["summary"], r["cfg"]
    method = METHOD[r["cond"]]
    model_short = r["run_id"].split("_")[0]
    params = next((p for p in PARAM_B if p.lower() == model_short.split("-")[-1]), None)

    acc_d = metric.per_person_accuracy(dev_drop)
    acc_w = metric.per_person_accuracy(dev_worst)
    ret = metric.per_person_accuracy(dev_retest)
    rnd = metric.per_person_accuracy(dev_rand)
    d_lo, d_hi = ci(acc_d)
    w_lo, w_hi = ci(acc_w)
    rel_d = (acc_d / ret.reindex(acc_d.index)).replace([np.inf, -np.inf], np.nan)
    rel_lo, rel_hi = ci(rel_d)

    counts = parsed.status.value_counts().to_dict()
    n_calls = len(parsed)
    cost_p = ROOT / "runs" / r["run_id"] / "cost.json"
    cost = json.loads(cost_p.read_text()) if cost_p.exists() else {}
    tot, stages = cost.get("total", {}), cost.get("by_stage", {})

    ic = ITEMS.set_index("col")["item_class"]
    row = {
        # ---- identity -------------------------------------------------
        "method": method,
        "method_label": METHOD_LABEL[method],
        "paper": {"grounded": "arXiv:2411.10109", "psii": "arXiv:2603.16142",
                  "zero_shot_reference": "Toubia et al. 2505.17479"}[method],
        "model": f"Qwen3-{params}" if params else model_short,
        "parameters": params,
        "param_count_b": PARAM_B.get(params),
        "condition": r["cond"],
        "run_id": r["run_id"],
        "sample": "full" if s["n_personas"] > 1000 else "pilot",
        "N_respondents": s["n_personas"],
        "n_calls": n_calls,
        "n_scored_cells_dropped": int(dev_drop.notna().sum().sum()),
        "n_scored_cells_worstcase": int(dev_worst.notna().sum().sum()),
        # ---- prompt configuration -------------------------------------
        "persona_source": cfg.get("variant") or ("demographic_profile" if method == "psii" else None),
        "uses_expert_reflections": bool(cfg.get("reflections")),
        "uses_chain_of_thought": bool(cfg.get("cot")),
        "uses_hidden_state_injection": method == "psii",
        "psii_coef": CFG_Y.get("psii", {}).get("coef") if method == "psii" else None,
        "psii_noise_std": (CFG_Y.get("psii", {}).get("noise_std", {}) or {}).get("default") if method == "psii" else None,
        "psii_seed": CFG_Y.get("psii", {}).get("seed") if method == "psii" else None,
        "backend": cfg.get("backend"),
        "temperature": cfg.get("temperature"),
        "max_new_tokens": cfg.get("max_new_tokens"),
        "elicitation": cfg.get("elicitation"),
        # ---- accuracy, both protocols (percent) ------------------------
        "acc_dropped_pct": 100 * acc_d.mean(),
        "acc_dropped_ci_low": 100 * d_lo,
        "acc_dropped_ci_high": 100 * d_hi,
        "acc_dropped_sd_across_people": 100 * acc_d.std(ddof=1),
        "acc_worstcase_pct": 100 * acc_w.mean(),
        "acc_worstcase_ci_low": 100 * w_lo,
        "acc_worstcase_ci_high": 100 * w_hi,
        "protocol_gap_pp": 100 * (acc_d.mean() - acc_w.mean()),
        # ---- matched baselines & relative ------------------------------
        "human_retest_same_mask_pct": 100 * ret.mean(),
        "random_same_mask_pct": 100 * rnd.mean(),
        "human_relative_dropped": acc_d.mean() / ret.mean(),
        "human_relative_worstcase": acc_w.mean() / ret.mean(),
        "human_relative_ci_low": rel_lo,
        "human_relative_ci_high": rel_hi,
        "lift_over_random_pp": 100 * (acc_d.mean() - rnd.mean()),
        "ceiling_gap_pp": 100 * (ret.mean() - acc_d.mean()),
        "pct_of_headroom_captured": 100 * (acc_d.mean() - rnd.mean()) / (ret.mean() - rnd.mean()),
        # ---- parsing ----------------------------------------------------
        "parse_rate": counts.get("parsed", 0) / n_calls,
        "n_parsed": counts.get("parsed", 0),
        "n_out_of_range": counts.get("out_of_range", 0),
        "n_no_number": counts.get("no_number", 0),
        # ---- cost / compute --------------------------------------------
        "gpu_hours": tot.get("gpu_hours"),
        "usd": tot.get("usd"),
        "usd_per_100_respondents": (tot.get("usd") / s["n_personas"] * 100) if tot.get("usd") else None,
        "prompt_tokens": tot.get("prompt_tokens"),
        "completion_tokens": tot.get("completion_tokens"),
        "completion_tokens_per_call": (tot.get("completion_tokens") / tot["calls"]) if tot.get("calls") else None,
        "prompt_tokens_per_call": (tot.get("prompt_tokens") / tot["calls"]) if tot.get("calls") else None,
        "seconds_per_call": (tot.get("seconds") / tot["calls"]) if tot.get("calls") else None,
        "stage_reflect_calls": stages.get("reflect", {}).get("calls", 0),
        "stage_route_calls": stages.get("route", {}).get("calls", 0),
        "stage_predict_calls": stages.get("predict", {}).get("calls", 0),
        "stage_reflect_usd": stages.get("reflect", {}).get("usd"),
        "acc_per_gpu_hour": (100 * acc_d.mean() / tot["gpu_hours"]) if tot.get("gpu_hours") else None,
        # ---- published anchors -----------------------------------------
        **{f"anchor_{k}": v for k, v in ANCHORS.items()},
    }
    for cls in ("discrete-choice", "rating-scale", "numeric-estimate"):
        cols = [c for c in dev_drop.columns if ic.get(c) == cls]
        key = cls.replace("-", "_")
        row[f"acc_{key}_dropped_pct"] = 100 * (1 - dev_drop[cols]).stack().mean() if cols else np.nan
        row[f"acc_{key}_worstcase_pct"] = 100 * (1 - dev_worst[cols]).stack().mean() if cols else np.nan
        sub = parsed[parsed.item_id.str.upper().map(ic).eq(cls)]
        row[f"parse_rate_{key}"] = sub.status.eq("parsed").mean() if len(sub) else np.nan
    return row


def task_rows(r, dev_drop, dev_worst, dev_retest, dev_rand, parsed) -> list[dict]:
    method = METHOD[r["cond"]]
    model_short = r["run_id"].split("_")[0]
    params = next((p for p in PARAM_B if p.lower() == model_short.split("-")[-1]), None)
    t_drop = metric.respondent_task_accuracy(dev_drop)
    t_worst = metric.respondent_task_accuracy(dev_worst)
    t_ret = metric.respondent_task_accuracy(dev_retest)
    t_rnd = metric.respondent_task_accuracy(dev_rand)
    task_of = ITEMS.set_index("col")["task"]
    out = []
    for task in sorted(t_drop.columns):
        cols = [c for c in dev_drop.columns if task_of.get(c) == task]
        lo, hi = ci(t_drop[task])
        sub = parsed[parsed.item_id.str.upper().map(task_of).eq(task)]
        out.append({
            "method": method, "model": f"Qwen3-{params}", "parameters": params,
            "sample": "full" if len(dev_drop) > 1000 else "pilot",
            "run_id": r["run_id"], "task": task,
            "n_items": len(cols), "n_respondents": int(t_drop[task].notna().sum()),
            "n_cells_dropped": int(dev_drop[cols].notna().sum().sum()),
            "acc_dropped_pct": 100 * t_drop[task].mean(),
            "acc_dropped_ci_low": 100 * lo, "acc_dropped_ci_high": 100 * hi,
            "acc_worstcase_pct": 100 * t_worst[task].mean(),
            "human_retest_same_mask_pct": 100 * t_ret[task].mean(),
            "random_same_mask_pct": 100 * t_rnd[task].mean(),
            "human_relative_dropped": t_drop[task].mean() / t_ret[task].mean(),
            "lift_over_random_pp": 100 * (t_drop[task].mean() - t_rnd[task].mean()),
            "parse_rate": sub.status.eq("parsed").mean() if len(sub) else np.nan,
            "item_classes": ",".join(sorted({ITEMS.set_index("col")["item_class"].get(c) for c in cols})),
        })
    return out


def item_rows(r, dev_drop, dev_worst, dev_retest, dev_rand, parsed) -> list[dict]:
    method = METHOD[r["cond"]]
    model_short = r["run_id"].split("_")[0]
    params = next((p for p in PARAM_B if p.lower() == model_short.split("-")[-1]), None)
    meta = ITEMS.set_index("col")
    routing = {}
    rp = ROOT / "routing" / f"{model_short}.json"
    if method == "grounded" and rp.exists():
        routing = json.loads(rp.read_text())
    acc_d, acc_w = 1 - dev_drop, 1 - dev_worst
    acc_r, acc_n = 1 - dev_retest, 1 - dev_rand
    pr = parsed.assign(col=parsed.item_id.str.upper()).groupby("col").status.apply(lambda s: s.eq("parsed").mean())
    out = []
    for col in dev_drop.columns:
        if col not in meta.index:
            continue
        m = meta.loc[col]
        lo, hi = ci(acc_d[col])
        opts = json.loads(m.options_json) if isinstance(m.options_json, str) else None
        out.append({
            "method": method, "model": f"Qwen3-{params}", "parameters": params,
            "sample": "full" if len(dev_drop) > 1000 else "pilot",
            "run_id": r["run_id"],
            "item_id": m.item_id, "formatted_column": col, "qid": m.qid,
            "task": m.task, "item_class": m.item_class, "kind": m.kind,
            "n_options": len(opts) if opts else None,
            "score_min": m.score_min, "score_max": m.score_max,
            "is_anchoring_decile": bool(m.anchoring_decile),
            "routed_expert": routing.get(m.item_id),
            "n_cells": int(dev_drop[col].notna().sum()),
            "parse_rate": float(pr.get(col, np.nan)),
            "acc_dropped_pct": 100 * acc_d[col].mean(),
            "acc_dropped_ci_low": 100 * lo, "acc_dropped_ci_high": 100 * hi,
            "acc_worstcase_pct": 100 * acc_w[col].mean() if col in acc_w else np.nan,
            "human_retest_same_mask_pct": 100 * acc_r[col].mean(),
            "random_same_mask_pct": 100 * acc_n[col].mean(),
            "human_relative_dropped": acc_d[col].mean() / acc_r[col].mean(),
            "lift_over_random_pp": 100 * (acc_d[col].mean() - acc_n[col].mean()),
            "question_text_120": str(m.question_text)[:120].replace("\n", " "),
        })
    return out


def person_rows(r, dev_drop, dev_worst, dev_retest, dev_rand, parsed) -> list[dict]:
    method = METHOD[r["cond"]]
    model_short = r["run_id"].split("_")[0]
    params = next((p for p in PARAM_B if p.lower() == model_short.split("-")[-1]), None)
    a_d = metric.per_person_accuracy(dev_drop)
    a_w = metric.per_person_accuracy(dev_worst)
    a_r = metric.per_person_accuracy(dev_retest)
    a_n = metric.per_person_accuracy(dev_rand)
    n_ans = parsed.groupby("pid").size()
    pr = parsed.assign(ok=parsed.status.eq("parsed")).groupby("pid").ok.mean()
    df = pd.DataFrame({
        "acc_dropped": a_d, "acc_worstcase": a_w,
        "human_retest_same_mask": a_r, "random_same_mask": a_n,
    })
    df["n_calls"] = n_ans.reindex(df.index)
    df["parse_rate"] = pr.reindex(df.index)
    df["n_cells_dropped"] = dev_drop.notna().sum(axis=1).reindex(df.index)
    df["human_relative_dropped"] = df.acc_dropped / df.human_retest_same_mask
    df["tok_persona_summary"] = PERSONAS.tok_summary.reindex(df.index)
    df["tok_persona_text"] = PERSONAS.tok_text.reindex(df.index)
    df = df.reset_index().rename(columns={"index": "pid", "TWIN_ID": "pid"})
    df.insert(0, "run_id", r["run_id"])
    df.insert(0, "sample", "full" if len(dev_drop) > 1000 else "pilot")
    df.insert(0, "parameters", params)
    df.insert(0, "model", f"Qwen3-{params}")
    df.insert(0, "method", method)
    return df.to_dict("records")


def head_to_head(by_task: pd.DataFrame) -> pd.DataFrame:
    """model size x task, every method side by side + deltas."""
    full = by_task[by_task["sample"] == "full"]
    piv = full.pivot_table(index=["parameters", "task", "n_items"],
                           columns="method",
                           values=["acc_dropped_pct", "acc_worstcase_pct", "parse_rate"])
    piv.columns = [f"{m}_{a}" for a, m in piv.columns]
    piv = piv.reset_index()
    ref = full[full.method == "zero_shot_reference"].set_index(["parameters", "task"])
    idx = pd.MultiIndex.from_frame(piv[["parameters", "task"]])
    for col in ("human_retest_same_mask_pct", "random_same_mask_pct"):
        piv[col] = ref[col].reindex(idx).to_numpy()
    for m in ("grounded", "psii"):
        a, z = f"{m}_acc_dropped_pct", "zero_shot_reference_acc_dropped_pct"
        if a in piv and z in piv:
            piv[f"{m}_minus_zeroshot_pp"] = piv[a] - piv[z]
    if {"grounded_acc_dropped_pct", "psii_acc_dropped_pct"} <= set(piv):
        piv["grounded_minus_psii_pp"] = piv.grounded_acc_dropped_pct - piv.psii_acc_dropped_pct
        cands = ["grounded_acc_dropped_pct", "psii_acc_dropped_pct",
                 "zero_shot_reference_acc_dropped_pct"]
        have = [c for c in cands if c in piv]
        piv["best_method"] = piv[have].idxmax(axis=1).str.replace("_acc_dropped_pct", "", regex=False)
    return piv.sort_values(["parameters", "task"])


def main() -> None:
    OUT.mkdir(exist_ok=True)
    runs, R, T, I, P = discover_runs(), [], [], [], []
    print(f"exporting {len(runs)} runs")
    for r in runs:
        parsed, dd, dw, dr, dn = frames(r["run_id"], TRUTH_D, WAVE4_D)
        row = run_row(r, parsed, dd, dw, dr, dn)
        # reconcile against the run's own committed summary.json
        for key, got in (("headline_acc_dropped", row["acc_dropped_pct"]),
                         ("headline_acc_worstcase", row["acc_worstcase_pct"])):
            exp = r["summary"][key]
            assert abs(got - exp) < 0.02, f"{r['run_id']} {key}: rebuilt {got:.4f} vs summary {exp:.4f}"
        R.append(row)
        T += task_rows(r, dd, dw, dr, dn, parsed)
        I += item_rows(r, dd, dw, dr, dn, parsed)
        P += person_rows(r, dd, dw, dr, dn, parsed)
        print(f"  ok {r['run_id']:<62} {row['acc_dropped_pct']:.2f} / {row['acc_worstcase_pct']:.2f}")

    runs_df = pd.DataFrame(R).sort_values(["method", "param_count_b", "sample"])
    task_df = pd.DataFrame(T).sort_values(["method", "parameters", "task"])
    item_df = pd.DataFrame(I).sort_values(["method", "parameters", "task", "item_id"])
    pers_df = pd.DataFrame(P).sort_values(["method", "parameters", "pid"])

    # zero-shot deltas on the run-level sheet
    zs = runs_df[runs_df.method == "zero_shot_reference"].set_index(["parameters", "sample"])
    for c, src in (("zeroshot_acc_dropped_pct", "acc_dropped_pct"),
                   ("zeroshot_acc_worstcase_pct", "acc_worstcase_pct")):
        runs_df[c] = zs[src].reindex(
            pd.MultiIndex.from_frame(runs_df[["parameters", "sample"]])).to_numpy()
    runs_df["delta_vs_zeroshot_dropped_pp"] = runs_df.acc_dropped_pct - runs_df.zeroshot_acc_dropped_pct
    runs_df["delta_vs_zeroshot_worstcase_pp"] = runs_df.acc_worstcase_pct - runs_df.zeroshot_acc_worstcase_pct
    runs_df["delta_vs_frontier_summary_pp"] = runs_df.acc_dropped_pct - ANCHORS["frontier_summary_paper"]

    h2h = head_to_head(task_df)
    for name, df in (("method_runs", runs_df), ("method_by_task", task_df),
                     ("method_by_item", item_df), ("method_by_person", pers_df),
                     ("method_head_to_head", h2h)):
        p = OUT / f"{name}.csv"
        df.to_csv(p, index=False, float_format="%.6g")
        print(f"wrote {p.relative_to(ROOT)}  {df.shape[0]} rows x {df.shape[1]} cols")


if __name__ == "__main__":
    main()

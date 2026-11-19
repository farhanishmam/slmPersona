"""Why do the added methods lose to plain zero-shot? Three diagnostics.

    python scripts/analysis/diagnostics.py   -> analysis/diagnostic_*.csv

1. BASELINES (analysis/diagnostic_baselines.csv)
   Scores every condition under the official metric alongside a CONSTANT
   predictor that answers the population median for every respondent — i.e.
   zero personalisation. The paper's only baseline is uniform random (59.17%),
   which is far weaker and flatters every method.

2. DISTRIBUTIONS (analysis/diagnostic_distributions.csv)
   Per categorical item: does the model differentiate people at all
   (sd_ratio), how concentrated is it (top1_share, n_distinct), and how far is
   its answer distribution from the human one (tv_distance)?

3. PER-TASK vs CONSTANT (analysis/diagnostic_by_task_vs_constant.csv)
   Which of the 17 tasks, if any, reward personalisation.

Together these separate two things the headline accuracy conflates:
"is the model aiming at the right population centre?" (a prior) versus
"does the model track *this* person?" (personalisation).
"""
from __future__ import annotations
import pathlib, sys
import numpy as np, pandas as pd

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file()); sys.path.insert(0, str(ROOT))
from src import metric  # noqa: E402

CSV = ROOT/"data/raw/LLM_simulation_results/GPT4.1-mini-simulation-llm-vs-human"
OUT = ROOT/"analysis"

RUNS = {
 ("zero_shot","0.6B"):"qwen3-0.6b_persona_summary_zero_shot_20260827",
 ("zero_shot","1.7B"):"qwen3-1.7b_persona_summary_zero_shot_20260827",
 ("zero_shot","4B"):  "qwen3-4b_persona_summary_zero_shot_20260827",
 ("grounded","0.6B"): "qwen3-0.6b_rich_self_report_grounding_summary_20260827_fullN",
 ("grounded","1.7B"): "qwen3-1.7b_rich_self_report_grounding_summary_20260827_fullN",
 ("grounded","4B"):   "qwen3-4b_rich_self_report_grounding_summary_20260827_fullN",
 ("psii","0.6B"):     "qwen3-0.6b_psii_demographic_20260827_all",
 ("psii","1.7B"):     "qwen3-1.7b_psii_demographic_20260828_all",
 ("psii","4B"):       "qwen3-4b_psii_demographic_20260830_all",
 ("psii","8B"):       "qwen3-8b_psii_demographic_20260831_all",
}

truth_raw = metric.load_formatted_csv(CSV/"responses_wave1_3_formatted.csv")
wave4_raw = metric.load_formatted_csv(CSV/"responses_wave4_formatted.csv")
llm_raw   = metric.load_formatted_csv(CSV/"responses_llm_imputed_formatted.csv")
ITEMS = pd.read_parquet(ROOT/"data/processed/items.parquet"); ITEMS["col"]=ITEMS.item_id.str.upper()
META = ITEMS.set_index("col")
SCORED = [c for c in truth_raw.columns if c in metric.COLUMN_MINMAX]
TH = metric.decile_thresholds(truth_raw)

def const_frame(fn):
    return pd.DataFrame({c: np.repeat(fn(truth_raw[c]), len(truth_raw)) for c in SCORED},
                        index=truth_raw.index)

T = metric.apply_decile_transform(truth_raw, TH)
W = metric.apply_decile_transform(wave4_raw, TH)
L = metric.apply_decile_transform(llm_raw, TH)
CMED  = metric.apply_decile_transform(const_frame(lambda s: s.median()), TH)
CMODE = metric.apply_decile_transform(const_frame(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan), TH)

def load_pred(rid):
    p = pd.read_csv(ROOT/"results"/rid/"parsed.csv")
    pr = p.pivot(index="pid", columns="item_id", values="value")
    pr.columns = [c.upper() for c in pr.columns]; pr.index.name = "TWIN_ID"
    return metric.apply_decile_transform(pr, TH), p

def official(pred):
    t, _w, p = metric.mask_to_common(T, W, pred)
    return metric.per_person_accuracy(metric.per_item_deviation(p, t)).mean()*100

def task_acc(pred):
    t, _w, p = metric.mask_to_common(T, W, pred)
    return metric.respondent_task_accuracy(metric.per_item_deviation(p, t)).mean()*100

def main():
    OUT.mkdir(exist_ok=True)
    preds = {"human retest (wave4)": W, "GPT-4.1-mini text persona (authors)": L,
             "CONSTANT population median": CMED, "CONSTANT population mode": CMODE}
    parsed_by = {}
    for (m, s), rid in RUNS.items():
        pr, raw = load_pred(rid); preds[f"{m} {s}"] = pr; parsed_by[f"{m} {s}"] = raw

    base = pd.DataFrame([{"predictor": k, "official_acc_pct": official(v)} for k, v in preds.items()])
    base["minus_constant_median_pp"] = base.official_acc_pct - base.loc[
        base.predictor == "CONSTANT population median", "official_acc_pct"].iloc[0]
    base["is_personalised"] = ~base.predictor.str.startswith("CONSTANT")
    base = base.sort_values("official_acc_pct", ascending=False)
    base.to_csv(OUT/"diagnostic_baselines.csv", index=False, float_format="%.4g")

    per_task = pd.DataFrame({k: task_acc(v) for k, v in preds.items()})
    model_cols = [c for c in per_task.columns if not c.startswith("CONSTANT") and "retest" not in c]
    per_task["best_model"] = per_task[model_cols].max(axis=1)
    per_task["best_model_minus_constant_pp"] = per_task.best_model - per_task["CONSTANT population median"]
    per_task.sort_values("best_model_minus_constant_pp", ascending=False).to_csv(
        OUT/"diagnostic_by_task_vs_constant.csv", float_format="%.4g")

    rows = []
    for key, pr in preds.items():
        if key.startswith("CONSTANT") or "retest" in key:
            continue
        for col in pr.columns:
            if col not in META.index or META.loc[col].kind not in ("mc", "matrix"):
                continue
            k = int(META.loc[col].prompt_max)
            h = truth_raw[col].dropna(); mo = pr[col].dropna()
            if len(h) < 50 or len(mo) < 50:
                continue
            hv = h.value_counts(normalize=True).reindex(range(1, k+1)).fillna(0)
            mv = mo.value_counts(normalize=True).reindex(range(1, k+1)).fillna(0)
            joint = pd.DataFrame({"t": truth_raw[col], "p": pr[col]}).dropna()
            rows.append(dict(predictor=key, col=col, task=META.loc[col].task,
                n_options=k, human_sd=h.std(), model_sd=mo.std(),
                sd_ratio=mo.std()/h.std() if h.std() > 0 else np.nan,
                tv_distance=0.5*np.abs(hv-mv).sum(),
                model_top1_share=mv.max(), human_top1_share=hv.max(),
                n_distinct_model=int((mv > 0).sum()), n_distinct_human=int((hv > 0).sum()),
                corr_with_individual_truth=joint.p.corr(joint.t) if joint.p.std() > 0 else 0.0))
    dist = pd.DataFrame(rows)
    dist.to_csv(OUT/"diagnostic_distributions.csv", index=False, float_format="%.4g")

    print(base.round(2).to_string(index=False))
    print()
    print(dist.groupby("predictor").agg(sd_ratio=("sd_ratio","median"),
        tv=("tv_distance","mean"), top1=("model_top1_share","mean"),
        distinct=("n_distinct_model","mean"),
        corr=("corr_with_individual_truth","mean")).round(3).to_string())
    print(f"\nhuman: top1={dist.human_top1_share.mean():.3f} distinct={dist.n_distinct_human.mean():.2f}")
    print(f"\ntasks where some model beats the constant: "
          f"{(per_task.best_model_minus_constant_pp > 0).sum()} / {len(per_task)}")

if __name__ == "__main__":
    main()

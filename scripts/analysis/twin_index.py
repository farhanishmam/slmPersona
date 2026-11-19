"""A measurement framework that separates 'good prior' from 'good twin'.

The Toubia accuracy conflates two abilities:
  (a) knowing where the POPULATION sits   -- a prior, no persona needed
  (b) knowing where THIS PERSON sits      -- actual personalisation
and it rewards (a) so strongly that a constant predictor (75.5%) beats every
model ever run on this benchmark, including GPT-4.1-mini (71.7%). Worse, it
PUNISHES attempts at (b): with no individual signal, any added answer spread is
noise around the mode and strictly increases absolute error.

This script reports three things instead.

1. PSS - Personalisation Skill Score  (a Murphy-style skill score)
       PSS = (A_model - A_constant) / (A_human_retest - A_constant)
   1.0  = predicts individuals as well as they predict themselves two weeks on
   0.0  = no better than ignoring the person entirely
   <0   = actively worse than ignoring the person
   Unlike raw accuracy, PSS cannot be gamed by mode collapse: the constant
   scores exactly 0 by construction.

2. ERROR DECOMPOSITION  (why a method loses, per item, values range-normalised)
       MSE_model - MSE_constant  =  bias^2  +  var_pred  -  2*cov
   aim_error    = bias^2     mis-aimed prior (wrong population centre)
   spread_cost  = var_pred   diversity the model cannot justify
   signal_credit= 2*cov      personalisation genuinely earned
   A method beats the constant only when signal_credit > aim_error+spread_cost.

3. DFS - Distributional Fidelity Score = 1 - mean total-variation distance
   between the model's and the humans' answer distribution per item. This is
   what population-simulation work (e.g. PSII) actually optimises, and it is
   invisible to the accuracy metric.

PSS and DFS are reported as a PAIR, not collapsed: they are close to orthogonal
here, and the interesting result is that methods trade one for the other.

    python scripts/analysis/twin_index.py   -> analysis/twin_index.csv
"""
from __future__ import annotations
import pathlib, sys
import numpy as np, pandas as pd

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file()); sys.path.insert(0, str(ROOT))
from src import metric  # noqa: E402

CSV = ROOT/"data/raw/LLM_simulation_results/GPT4.1-mini-simulation-llm-vs-human"
OUT = ROOT/"analysis"
# asked without their matrix row label before the 2026-09-03 fix
BROKEN_TASKS = {"conjunction problem (Linda)", "non-separability of risks and benefits",
                "prob matching vs. max"}

RUNS = {
 "zero-shot 0.6B": "qwen3-0.6b_persona_summary_zero_shot_20260827",
 "zero-shot 1.7B": "qwen3-1.7b_persona_summary_zero_shot_20260827",
 "zero-shot 4B":   "qwen3-4b_persona_summary_zero_shot_20260827",
 "grounded 0.6B":  "qwen3-0.6b_rich_self_report_grounding_summary_20260827_fullN",
 "grounded 1.7B":  "qwen3-1.7b_rich_self_report_grounding_summary_20260827_fullN",
 "grounded 4B":    "qwen3-4b_rich_self_report_grounding_summary_20260827_fullN",
 "PSII 0.6B":      "qwen3-0.6b_psii_demographic_20260827_all",
 "PSII 1.7B":      "qwen3-1.7b_psii_demographic_20260828_all",
 "PSII 4B":        "qwen3-4b_psii_demographic_20260830_all",
 "PSII 8B":        "qwen3-8b_psii_demographic_20260831_all",
}

truth_raw = metric.load_formatted_csv(CSV/"responses_wave1_3_formatted.csv")
wave4_raw = metric.load_formatted_csv(CSV/"responses_wave4_formatted.csv")
llm_raw   = metric.load_formatted_csv(CSV/"responses_llm_imputed_formatted.csv")
ITEMS = pd.read_parquet(ROOT/"data/processed/items.parquet"); ITEMS["col"] = ITEMS.item_id.str.upper()
META = ITEMS.set_index("col")
CLEAN = {c for c in META.index if META.loc[c].task not in BROKEN_TASKS}
SCORED = [c for c in truth_raw.columns if c in metric.COLUMN_MINMAX]
TH = metric.decile_thresholds(truth_raw)

const_med = pd.DataFrame({c: np.repeat(truth_raw[c].median(), len(truth_raw)) for c in SCORED},
                         index=truth_raw.index)
T, W, L, C = (metric.apply_decile_transform(d, TH) for d in (truth_raw, wave4_raw, llm_raw, const_med))


def official_acc(pred, clean_only: bool) -> float:
    t, _w, p = metric.mask_to_common(T, W, pred)
    if clean_only:
        keep = [c for c in t.columns if c in CLEAN]
        t, p = t[keep], p[keep]
    return metric.per_person_accuracy(metric.per_item_deviation(p, t)).mean()*100


def identity_sensitivity(pred, clean_only: bool, seeds=(0, 1, 2, 3, 4)) -> float:
    """How many accuracy points are lost when each set of predictions is scored
    against a RANDOM OTHER respondent instead of its own?

    This is the sharpest validity probe available: a metric that measures
    'twin-ness' must punish assigning predictions to the wrong person. Whatever
    survives the shuffle is generic population-level answering, not simulation
    of an individual.
    """
    real = official_acc(pred, clean_only)
    drops = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        idx = pred.index.to_numpy().copy(); rng.shuffle(idx)
        sh = pred.copy(); sh.index = idx
        drops.append(real - official_acc(sh.sort_index(), clean_only))
    return float(np.mean(drops))


def decompose(pred, clean_only: bool) -> dict:
    """Per-item MSE decomposition on range-normalised values, averaged."""
    aim, spread, signal, corrs, tvs, n = [], [], [], [], [], 0
    # NB: compare against the DECILE-TRANSFORMED truth (T), not truth_raw —
    # predictions are decile-transformed, and the 4 anchoring columns are raw
    # dollar/count values whose scale would otherwise dominate every average.
    cols = [c for c in pred.columns if c in META.index and c in T.columns]
    for col in cols:
        if clean_only and col not in CLEAN:
            continue
        lo, hi = metric.COLUMN_MINMAX[col]; rng = hi - lo
        j = pd.DataFrame({"t": T[col], "p": pred[col]}).dropna()
        if len(j) < 50:
            continue
        t, p = j.t/rng, j.p/rng
        aim.append((p.mean() - t.mean())**2)
        spread.append(p.var(ddof=0))
        signal.append(2*((p - p.mean())*(t - t.mean())).mean())
        corrs.append(p.corr(t) if p.std() > 0 else 0.0)
        k = int(META.loc[col].prompt_max) if META.loc[col].kind in ("mc", "matrix") else None
        if k:
            hv = T[col].dropna().value_counts(normalize=True).reindex(range(1, k+1)).fillna(0)
            mv = pred[col].dropna().value_counts(normalize=True).reindex(range(1, k+1)).fillna(0)
            tvs.append(0.5*np.abs(hv - mv).sum())
        n += 1
    return dict(n_items=n, aim_error=np.mean(aim), spread_cost=np.mean(spread),
                signal_credit=np.mean(signal),
                net_vs_constant=np.mean(aim) + np.mean(spread) - np.mean(signal),
                mean_corr=np.nanmean(corrs), dfs=1 - np.mean(tvs) if tvs else np.nan)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    preds = {"human retest (ceiling)": W, "GPT-4.1-mini (frontier)": L, "CONSTANT median": C}
    for name, rid in RUNS.items():
        p = pd.read_csv(ROOT/"results"/rid/"parsed.csv")
        pr = p.pivot(index="pid", columns="item_id", values="value")
        pr.columns = [c.upper() for c in pr.columns]; pr.index.name = "TWIN_ID"
        preds[name] = metric.apply_decile_transform(pr, TH)

    rows = []
    for clean in (False, True):
        a_const = official_acc(C, clean)
        a_human = official_acc(W, clean)
        h_ident = identity_sensitivity(W, clean)
        for name, pr in preds.items():
            a = official_acc(pr, clean)
            d = decompose(pr, clean)
            ident = 0.0 if name.startswith("CONSTANT") else identity_sensitivity(pr, clean)
            rows.append({"predictor": name, "item_set": "clean_92" if clean else "all_122",
                         "accuracy_pct": a, "acc_constant_pct": a_const, "acc_human_pct": a_human,
                         "PSS": (a - a_const)/(a_human - a_const), "DFS": d.pop("dfs"),
                         "identity_sensitivity_pp": ident,
                         "identity_ratio_vs_human": ident/h_ident, **d})
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"twin_index.csv", index=False, float_format="%.5g")

    show = df[df.item_set == "clean_92"].sort_values("PSS", ascending=False)
    print("=== Twin measurement profile (clean 92 items) ===")
    print(show[["predictor", "accuracy_pct", "PSS", "DFS", "identity_sensitivity_pp",
                "identity_ratio_vs_human", "mean_corr", "aim_error", "spread_cost",
                "signal_credit"]].round(4).to_string(index=False))
    print("\nPSS: 1=human-level personalisation, 0=no better than ignoring the person, <0=harmful")
    print("DFS: 1=simulated population distribution matches the real one")
    print("identity_sensitivity_pp: accuracy lost when predictions are scored against a RANDOM")
    print("  OTHER respondent. Whatever survives the shuffle is not simulation of an individual.")


if __name__ == "__main__":
    main()

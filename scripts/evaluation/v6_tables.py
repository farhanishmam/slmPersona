"""Cross-run tables in the team's format (Jay's results/final_analysis/ on main).

Reads each run's results/{run_id}/scoring_v6/ (python -m src.score_v6) and writes:

    {cond}_bootstrap_ci_v6.csv                        = full_text_persona_bootstrap_ci_v6.csv
    {left}_minus_{right}_paired_bootstrap.csv         = full_minus_empty_paired_bootstrap.csv
    task_level_{left}_vs_{right}_long.csv             = task_level_full_vs_empty_long.csv
    task_level_{left}_minus_{right}.csv               = task_level_full_minus_empty.csv
    task_level_{left}_minus_{right}_paired_bootstrap_ci.csv       = task_level_paired_bootstrap_ci.csv
    task_level_{left}_minus_{right}_paired_bootstrap_ci_wide.csv  = task_level_paired_bootstrap_ci_wide.csv
    main_results_{left}_minus_{right}.md              the two README tables
    environment_check.csv                             per pair: same environment, differs, or unknown

A contrast compares two runs only when they share GPU type, backend, dtype,
model revision and torch/transformers/vllm versions (src/provenance.py), as
Jay requires for his conditions. Otherwise the script stops, unless
--allow-mixed-env; then environment_check.csv and the markdown say so.

With left=full and right=empty the column names are exactly his. All CIs are
participant bootstraps with 10,000 replicates and seed 42 over participants in
dataset order, paired across conditions (one resample per replicate shared by
both conditions). The single-condition CIs reproduce his published human CI
bit for bit (tests/test_score_v6.py). The paired and task-level loops follow
his notebooks' pattern; his own final_analysis script is not on the repo, so
those two cannot be checked digit by digit.

    python scripts/evaluation/v6_tables.py --preset matrixfix_2026_09
    python scripts/evaluation/v6_tables.py --run zero_shot=RUN_A --run grounded=RUN_B \\
        --contrast grounded:zero_shot --out results/final_analysis_v6
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT))
from src import score_v6  # noqa: E402

_MF = "twin2k-matrixfix"
PRESETS = {
    # The September 2026 corrected campaign (repair/README.md), all N=2,058.
    "matrixfix_2026_09": {
        "runs": {
            "zero_shot": [f"qwen3-{s}_persona_summary_zero_shot_{_MF}-zero-20260908_merged122" for s in ("0.6b", "1.7b", "4b")],
            "grounded": [f"qwen3-{s}_rich_self_report_grounding_summary_{_MF}-ground-20260908_merged122"
                         for s in ("0.6b", "1.7b", "4b")],
            "psii": [f"qwen3-{s}_psii_demographic_{_MF}-psii-20260909_merged122" for s in ("0.6b", "1.7b", "4b", "8b")],
        },
        # Made before provenance recording; SageMaker history shows these ran on
        # L4, L40S and A10G GPUs and on two backends. Comparisons are flagged.
        "allow_mixed_env": True,
        # psii - zero_shot is a whole-method contrast (profile prompt + injection on the
        # transformers backend vs summary prompt on vLLM). Jay's design isolates the
        # vector with psii_demographic_shuffled and demographic_zero_shot (README).
        "contrasts": [("grounded", "zero_shot"), ("psii", "zero_shot")],
    },
}


def short_label(model: str) -> str:
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", model)
    return f"{m.group(1)}B" if m else model


def _size(model: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", model)
    return float(m.group(1)) if m else float("inf")


def load_scored(results_dir: pathlib.Path, run_id: str) -> dict:
    d = results_dir / run_id / "scoring_v6"
    meta = json.loads((d / "experiment_metadata.json").read_text())
    people = pd.read_csv(d / "participant_summary.csv", dtype={"pid": str})
    tasks = pd.read_csv(d / "all_participant_task_scores.csv", dtype={"pid": str})
    return {"run_id": run_id, "model": meta["model_label"], "people": people, "tasks": tasks,
            "complete": bool(meta.get("complete_cohort")), "environment": meta.get("environment")}


def environment_check(left: dict, right: dict) -> tuple[str, str]:
    """-> (status, details): "same", "differs" or "unknown" (no provenance)."""
    a, b = left.get("environment") or {}, right.get("environment") or {}
    if not a.get("fingerprint") or not b.get("fingerprint"):
        missing = [r["run_id"] for r, e in ((left, a), (right, b)) if not e.get("fingerprint")]
        return "unknown", f"no provenance record: {missing}"
    diffs = []
    for key in ("backend", "dtype", "model_revision"):
        if a.get(key) != b.get(key):
            diffs.append(f"{key}: {a.get(key)} vs {b.get(key)}")
    fa, fb = a["fingerprint"], b["fingerprint"]
    for key in ("gpu", "python"):
        if fa.get(key) != fb.get(key):
            diffs.append(f"{key}: {fa.get(key)} vs {fb.get(key)}")
    for pkg in sorted(set(fa.get("packages", {})) | set(fb.get("packages", {}))):
        if fa["packages"].get(pkg) != fb["packages"].get(pkg):
            diffs.append(f"{pkg}: {fa['packages'].get(pkg)} vs {fb['packages'].get(pkg)}")
    return ("differs", "; ".join(diffs)) if diffs else ("same", "")


def _signed(x: float, nd: int) -> str:
    return f"{x:+.{nd}f}".replace("-", "−")


# ---------------------------------------------------------------------------


def condition_ci_table(runs: list[dict]) -> pd.DataFrame:
    rows = [score_v6.bootstrap_ci_row(r["model"], r["people"])[0] for r in runs]
    return pd.DataFrame(rows, columns=score_v6.CI_COLUMNS)


def paired(left: dict, right: dict) -> pd.DataFrame:
    """Participants in both runs, in the left run's (dataset) order."""
    m = left["people"].merge(right["people"], on="pid", suffixes=("_l", "_r"), validate="one_to_one", sort=False)
    if not np.array_equal(m["human_accuracy_l"].to_numpy(), m["human_accuracy_r"].to_numpy()):
        raise RuntimeError(f"human benchmark differs between {left['run_id']} and {right['run_id']}")
    return m


def paired_contrast_row(left: dict, right: dict, lname: str, rname: str) -> dict:
    m = paired(left, right)
    lv, rv, hv = (m[c].to_numpy(dtype=float) for c in ("model_accuracy_l", "model_accuracy_r", "human_accuracy_l"))
    boot = score_v6.bootstrap_means({"l": lv, "r": rv, "h": hv})
    effect_lo, effect_hi = score_v6.ci95(boot["l"] - boot["r"])
    rel_lo, rel_hi = score_v6.ci95((boot["l"] - boot["r"]) / boot["h"])
    h = hv.mean()
    return {
        "model": left["model"], "n": len(m),
        f"{rname}_accuracy": rv.mean(), f"{lname}_accuracy": lv.mean(),
        f"{lname}_minus_{rname}": lv.mean() - rv.mean(),
        "effect_ci_low": effect_lo, "effect_ci_high": effect_hi,
        f"{rname}_human_relative": rv.mean() / h, f"{lname}_human_relative": lv.mean() / h,
        "relative_effect": (lv.mean() - rv.mean()) / h,
        "relative_effect_ci_low": rel_lo, "relative_effect_ci_high": rel_hi,
    }


def task_contrast(left: dict, right: dict, lname: str, rname: str) -> pd.DataFrame:
    pids = paired(left, right)["pid"]
    wide = {}
    for key, run in (("l", left), ("r", right)):
        t = run["tasks"].pivot(index="pid", columns="task", values="model_accuracy")
        wide[key] = t.loc[pids]
    human = left["tasks"].pivot(index="pid", columns="task", values="human_accuracy").loc[pids]
    tasks = sorted(wide["l"].columns)
    lv, rv = wide["l"][tasks].to_numpy(dtype=float), wide["r"][tasks].to_numpy(dtype=float)
    boot = score_v6.bootstrap_means({"d": lv - rv})["d"]
    lo, hi = score_v6.ci95(boot)
    out = pd.DataFrame({
        "model": short_label(left["model"]),
        "task": tasks,
        "n": int(len(pids)),
        f"{rname}_percent": 100 * np.nanmean(rv, axis=0),
        f"{lname}_percent": 100 * np.nanmean(lv, axis=0),
        "delta_pp": 100 * np.nanmean(lv - rv, axis=0),
        "ci95_low_pp": 100 * lo,
        "ci95_high_pp": 100 * hi,
        "human_percent": 100 * np.nanmean(human[tasks].to_numpy(dtype=float), axis=0),
    })
    out["ci_excludes_zero"] = (out.ci95_low_pp > 0) | (out.ci95_high_pp < 0)
    out["direction"] = np.select([out.ci95_low_pp > 0, out.ci95_high_pp < 0], ["positive", "negative"], "includes_zero")
    return out


def main_results_md(lname: str, rname: str, ci_l: pd.DataFrame, contrast: pd.DataFrame,
                    task_ci: pd.DataFrame) -> str:
    L, R = lname.replace("_", " "), rname.replace("_", " ")
    lines = [
        f"| Model | {R} | {L} (95% CI) | {L} − {R} (95% CI) | {L} human-relative (95% CI) |",
        "|---|---:|---:|---:|---:|",
    ]
    ci = ci_l.set_index("model")
    for row in contrast.itertuples(index=False):
        r = row._asdict()
        c = ci.loc[r["model"]]
        lines.append(
            f"| {r['model']} | {100 * r[f'{rname}_accuracy']:.4f}% "
            f"| {100 * c.accuracy:.4f}% [{100 * c.accuracy_ci_low:.4f}, {100 * c.accuracy_ci_high:.4f}] "
            f"| **{_signed(100 * r[f'{lname}_minus_{rname}'], 4)} pp** "
            f"[{_signed(100 * r['effect_ci_low'], 4)}, {_signed(100 * r['effect_ci_high'], 4)}] "
            f"| {100 * c.human_relative:.4f}% [{100 * c.relative_ci_low:.4f}, {100 * c.relative_ci_high:.4f}] |"
        )
    h = ci.iloc[0]
    lines.append(f"| Human retest | — | {100 * h.human_accuracy:.4f}% [{100 * h.human_ci_low:.4f}, "
                 f"{100 * h.human_ci_high:.4f}] | — | 100% |")
    lines += ["", "| Model | Largest positive effect | Δ (95% CI) | Largest negative effect | Δ (95% CI) |",
              "|---|---|---:|---|---:|"]
    fmt = lambda t: f"**{_signed(t.delta_pp, 3)} pp** [{_signed(t.ci95_low_pp, 3)}, {_signed(t.ci95_high_pp, 3)}]"
    for model, g in task_ci.groupby("model", sort=False):
        top, bottom = g.loc[g.delta_pp.idxmax()], g.loc[g.delta_pp.idxmin()]
        full = contrast.loc[contrast.model.map(short_label) == model, "model"].iloc[0]
        lines.append(f"| {full} | {top.task} | {fmt(top)} | {bottom.task} | {fmt(bottom)} |")
    return "\n".join(lines) + "\n"


def write_tables(runs: dict[str, list[dict]], contrasts: list[tuple[str, str]], out: pathlib.Path,
                 allow_mixed_env: bool = False) -> None:
    env_rows = []
    for lname, rname in contrasts:
        right = {r["model"]: r for r in runs[rname]}
        for left in runs[lname]:
            if left["model"] in right:
                status, details = environment_check(left, right[left["model"]])
                env_rows.append({"contrast": f"{lname}_minus_{rname}", "model": left["model"],
                                 "left_run": left["run_id"], "right_run": right[left["model"]]["run_id"],
                                 "status": status, "details": details})
    bad = [r for r in env_rows if r["status"] != "same"]
    if bad and not allow_mixed_env:
        lines = "\n".join(f"  {r['contrast']} {r['model']}: {r['status']} ({r['details']})" for r in bad)
        raise SystemExit(f"runs in these contrasts do not share one environment:\n{lines}\n"
                         "Re-run them on one GPU type and backend, or pass --allow-mixed-env.")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(env_rows, columns=["contrast", "model", "left_run", "right_run", "status", "details"]).to_csv(
        out / "environment_check.csv", index=False)
    cis = {}
    for cond, rs in runs.items():
        rs.sort(key=lambda r: _size(r["model"]))
        cis[cond] = condition_ci_table(rs)
        cis[cond].to_csv(out / f"{cond}_bootstrap_ci_v6.csv", index=False)
    for lname, rname in contrasts:
        right = {r["model"]: r for r in runs[rname]}
        pairs = [(left, right[left["model"]]) for left in runs[lname] if left["model"] in right]
        if not pairs:
            print(f"skip {lname}-{rname}: no model has both runs")
            continue
        tag = f"{lname}_minus_{rname}"
        contrast = pd.DataFrame([paired_contrast_row(l, r, lname, rname) for l, r in pairs])
        contrast.to_csv(out / f"{tag}_paired_bootstrap.csv", index=False)

        task_ci = pd.concat([task_contrast(l, r, lname, rname) for l, r in pairs], ignore_index=True)
        task_ci[["model", "task", f"{rname}_percent", f"{lname}_percent", "delta_pp", "human_percent"]].to_csv(
            out / f"task_level_{lname}_vs_{rname}_long.csv", index=False)
        task_ci[["model", "task", "n", f"{rname}_percent", f"{lname}_percent", "delta_pp", "ci95_low_pp",
                 "ci95_high_pp", "ci_excludes_zero", "direction"]].to_csv(
            out / f"task_level_{tag}_paired_bootstrap_ci.csv", index=False)

        deltas = task_ci.pivot(index="task", columns="model", values="delta_pp")[task_ci.model.unique()]
        summary = deltas.copy()
        summary["mean_delta"] = deltas.mean(axis=1)
        summary["n_models_helped"] = (deltas > 0).sum(axis=1)
        summary.reset_index().to_csv(out / f"task_level_{tag}.csv", index=False)

        cell = task_ci.assign(cell=[
            f"{t.delta_pp:+.3f} [{t.ci95_low_pp:+.3f}, {t.ci95_high_pp:+.3f}]" for t in task_ci.itertuples()])
        cell.pivot(index="task", columns="model", values="cell")[task_ci.model.unique()].reset_index().to_csv(
            out / f"task_level_{tag}_paired_bootstrap_ci_wide.csv", index=False)

        md = main_results_md(lname, rname, cis[lname], contrast, task_ci)
        flagged = [r for r in env_rows if r["contrast"] == tag and r["status"] != "same"]
        if flagged:
            md = (f"> Environment not verified as identical for {len(flagged)} of {len(contrast)} pairs "
                  "(see environment_check.csv). Treat these contrasts as provisional.\n\n") + md
        (out / f"main_results_{tag}.md").write_text(md)
        print(f"wrote {tag}: {', '.join(contrast.model)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--run", action="append", default=[], metavar="CONDITION=RUN_ID")
    ap.add_argument("--contrast", action="append", default=[], metavar="LEFT:RIGHT")
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    ap.add_argument("--out", default=str(ROOT / "results" / "final_analysis_v6"))
    ap.add_argument("--allow-mixed-env", action="store_true",
                    help="compare runs from different GPUs/backends/packages (flagged in the outputs)")
    args = ap.parse_args()

    spec_runs = {c: list(ids) for c, ids in PRESETS[args.preset]["runs"].items()} if args.preset else {}
    contrasts = list(PRESETS[args.preset]["contrasts"]) if args.preset else []
    for item in args.run:
        cond, run_id = item.split("=", 1)
        spec_runs.setdefault(cond, []).append(run_id)
    contrasts += [tuple(c.split(":", 1)) for c in args.contrast]
    if not spec_runs:
        ap.error("give --preset or at least one --run CONDITION=RUN_ID")

    results_dir = pathlib.Path(args.results_dir)
    runs = {c: [load_scored(results_dir, rid) for rid in ids] for c, ids in spec_runs.items()}
    partial = [r["run_id"] for rs in runs.values() for r in rs if not r["complete"]]
    if partial:
        print(f"warning: partial cohorts (not comparable to N=2,058 tables): {partial}")
    allow = args.allow_mixed_env or bool(args.preset and PRESETS[args.preset].get("allow_mixed_env"))
    write_tables(runs, contrasts, pathlib.Path(args.out), allow_mixed_env=allow)


if __name__ == "__main__":
    main()

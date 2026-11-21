"""Post hoc cross-model analysis of the completed LoRA campaign lora-final-paper-holdout-n200-001.

Reads the per-participant grader outputs downloaded read-only from Drive into
outputs/lora-cross-model-analysis-001/inputs/ (see inputs_manifest.json), plus
the population lookup baseline from outputs/population-baseline-001. The
analysis plan is outputs/lora-cross-model-analysis-001/protocol.json, written
before any statistic here was computed. The script first reproduces every
registered result exactly and stops if anything differs.

    python scripts/lora_cross_model_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import score_v6  # noqa: E402  (bootstrap helpers only; nothing is re-graded)

OUT = ROOT / "outputs" / "lora-cross-model-analysis-001"
INPUTS = OUT / "inputs"
LOOKUP = ROOT / "outputs/population-baseline-001/results/lora-final-lookup/scoring_v6/participant_summary.csv"
MODELS = ["Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"]
PARAMS_B = {"Qwen3-0.6B": 0.6, "Qwen3-1.7B": 1.7, "Qwen3-4B": 4.0, "Qwen3-8B": 8.0}
CONDITIONS = {"empty": "lora_empty", "personal": "lora_personal", "shuffled": "lora_shuffled"}
LABELS = {"empty": "Base (no adapter)", "personal": "Own adapter", "shuffled": "Stranger adapter"}
CONTRASTS = {"P-S": ("personal", "shuffled"), "S-E": ("shuffled", "empty"), "P-E": ("personal", "empty")}
CONTRAST_LABELS = {"P-S": "Own - stranger (identity; registered primary)",
                   "S-E": "Stranger - base (generic adapter effect)",
                   "P-E": "Own - base (total adapter effect; registered secondary)"}
PANEL_TITLES = {"P-S": "Own − stranger adapter\n(identity; registered primary)",
                "S-E": "Stranger adapter − base\n(generic adapter effect)",
                "P-E": "Own adapter − base\n(total; registered secondary)"}
SINGLE_FIELD_TASKS = {"Dominator neglect", "Omission bias", "Outcome bias"}
N_BOOT, SEED = 10_000, 42


# --------------------------------------------------------------------------- loading and gates

def load():
    protocol = json.loads((INPUTS / "final_protocol.json").read_text())
    pids = [str(p) for p in protocol["evaluation_pids"]]
    if len(pids) != 200 or len(set(pids)) != 200:
        raise ValueError("Registered cohort is not 200 unique participants")
    people, tasks, coverage, human = {}, {}, {}, None
    for model in MODELS:
        for condition, label in CONDITIONS.items():
            folder = INPUTS / model / label
            summary = pd.read_csv(folder / "participant_summary.csv", dtype={"pid": str})
            if summary.pid.duplicated().any() or set(summary.pid) != set(pids):
                raise ValueError(f"{model} {condition}: participant set differs from the registered cohort")
            summary = summary.set_index("pid").loc[pids]
            if human is None:
                human = summary.human_accuracy.to_numpy(float)
            elif not np.array_equal(human, summary.human_accuracy.to_numpy(float)):
                raise ValueError(f"{model} {condition}: human retest differs")
            people[model, condition] = summary.model_accuracy.to_numpy(float)
            table = pd.read_csv(folder / "all_participant_task_scores.csv", dtype={"pid": str})
            pivot = table.pivot(index="pid", columns="task", values="model_accuracy").loc[pids]
            if pivot.shape[1] != 17 or pivot.isna().any().any():
                raise ValueError(f"{model} {condition}: expected 17 complete task scores per person")
            if not np.allclose(pivot.mean(axis=1).to_numpy(), people[model, condition], atol=1e-12):
                raise ValueError(f"{model} {condition}: participant score is not the equal mean of 17 tasks")
            tasks[model, condition] = pivot
            fields = table.groupby("task")["n_fields"].max()
            metadata = json.loads((folder / "experiment_metadata.json").read_text())
            invalid_path = folder / "invalid_generation_records.csv"
            invalid = pd.read_csv(invalid_path) if invalid_path.exists() else pd.DataFrame()
            coverage[model, condition] = {**metadata["coverage"], "invalid_records": invalid.to_dict("records")}
    lookup = pd.read_csv(LOOKUP, dtype={"pid": str})
    if set(lookup.pid) != set(pids):
        raise ValueError("Lookup baseline covers different participants")
    lookup = lookup.set_index("pid").loc[pids]
    if not np.allclose(lookup.human_accuracy.to_numpy(float), human, atol=1e-12):
        raise ValueError("Lookup baseline human retest differs")
    migration = json.loads((INPUTS / "migration_8b_extract.json").read_text())
    new_8b = {str(p) for p in migration["new_target_pids"]}
    if len(new_8b) != 45 or not new_8b <= set(pids):
        raise ValueError("8B migration participant list is not 45 cohort members")
    return {"protocol": protocol, "pids": pids, "people": people, "tasks": tasks, "fields": fields,
            "coverage": coverage, "human": human, "lookup": lookup.model_accuracy.to_numpy(float),
            "new_8b": np.array([pid in new_8b for pid in pids])}


def bootstrap_indices(n: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    return np.stack([rng.integers(0, n, size=n) for _ in range(N_BOOT)])


def reproduce_registered(data, idx):
    """Gate: every registered mean and contrast must match comparison.json exactly."""
    checks = []
    for model in MODELS:
        report = json.loads((INPUTS / model / "comparison.json").read_text())
        for condition in CONDITIONS:
            ours, theirs = 100 * data["people"][model, condition].mean(), report["conditions"][condition]
            if not np.isclose(ours, theirs, rtol=0, atol=1e-9):
                raise ValueError(f"{model} {condition} mean {ours} != registered {theirs}")
        for contrast in report["paired_contrasts"]:
            delta = data["people"][model, contrast["left"]] - data["people"][model, contrast["right"]]
            low, high = score_v6.ci95(score_v6.bootstrap_means({"d": delta})["d"])
            joint = np.quantile(delta[idx].mean(axis=1), [0.025, 0.975])
            for name, ours, theirs in (("delta", 100 * delta.mean(), contrast["delta_pp"]),
                                       ("low", 100 * low, contrast["ci95_low_pp"]),
                                       ("high", 100 * high, contrast["ci95_high_pp"]),
                                       ("joint_low", 100 * joint[0], contrast["ci95_low_pp"]),
                                       ("joint_high", 100 * joint[1], contrast["ci95_high_pp"])):
                if not np.isclose(ours, theirs, rtol=0, atol=1e-9):
                    raise ValueError(f"{model} {contrast['left']}-{contrast['right']} {name}: {ours} != {theirs}")
            checks.append(f"{model} {contrast['left']}-{contrast['right']}")
    return {"reproduced": checks, "conditions_reproduced": len(MODELS) * len(CONDITIONS), "tolerance_pp": 1e-9}


# --------------------------------------------------------------------------- statistics

def summarize(values: np.ndarray, idx: np.ndarray, scale: float = 100.0) -> dict:
    values = np.asarray(values, float)
    draws = values[idx].mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    p = min(1.0, 2 * min((draws <= 0).mean(), (draws >= 0).mean()))
    return {"estimate": float(scale * values.mean()), "ci95": [float(scale * low), float(scale * high)],
            "p_boot_two_sided": float(p), "draws": draws * scale}


def public(stat: dict) -> dict:
    return {key: value for key, value in stat.items() if key != "draws"}


def holm(pvalues: dict) -> dict:
    order = sorted(pvalues, key=pvalues.get)
    m, running, adjusted = len(order), 0.0, {}
    for rank, key in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[key]))
        adjusted[key] = running
    return adjusted


def slope(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """OLS slope of y on x; y may be [..., len(x)]."""
    xc = x - x.mean()
    return (y - y.mean(axis=-1, keepdims=True)) @ xc / (xc @ xc)


def correlation_draws(a: np.ndarray, b: np.ndarray, idx: np.ndarray) -> np.ndarray:
    x, y = a[idx], b[idx]
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    return (x * y).sum(axis=1) / np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1))


def analyze(data, idx):
    people, human, lookup = data["people"], data["human"], data["lookup"]
    result = {}

    # A1 + A3: condition means and all three contrasts per model.
    conditions, contrasts, draws = {}, {}, {}
    for model in MODELS:
        conditions[model] = {}
        for condition in CONDITIONS:
            stat = summarize(people[model, condition], idx)
            ratio = people[model, condition][idx].mean(axis=1) / human[idx].mean(axis=1)
            conditions[model][condition] = {
                **public(stat),
                "relative_to_human": {"estimate": float(people[model, condition].mean() / human.mean()),
                                      "ci95": [float(v) for v in np.quantile(ratio, [0.025, 0.975])]},
                "minus_lookup": public(summarize(people[model, condition] - lookup, idx)),
                "minus_human": public(summarize(people[model, condition] - human, idx)),
            }
        contrasts[model] = {}
        for name, (left, right) in CONTRASTS.items():
            stat = summarize(people[model, left] - people[model, right], idx)
            draws[model, name] = stat["draws"]
            contrasts[model][name] = public(stat)
    result["condition_scores"] = conditions
    result["contrasts"] = contrasts
    result["human_retest"] = public(summarize(human, idx))
    result["lookup_baseline"] = public(summarize(lookup, idx))

    # A2: Holm across the four primary contrasts.
    primary = {model: contrasts[model]["P-S"]["p_boot_two_sided"] for model in MODELS}
    result["holm_primary"] = {"p_boot": primary, "holm_adjusted": holm(primary),
                              "note": "Sensitivity analysis; the registered plan has no multiplicity correction."}

    # A4: size comparisons.
    x = np.log10(np.array([PARAMS_B[m] for m in MODELS]))
    size = {}
    for name in ("P-S", "S-E", "P-E"):
        per_person = np.stack([people[m, CONTRASTS[name][0]] - people[m, CONTRASTS[name][1]] for m in MODELS])
        size[name] = size_block(per_person, x, idx)
    size["empty"] = size_block(np.stack([people[m, "empty"] for m in MODELS]), x, idx)
    adjacent = {}
    for a, b in zip(MODELS, MODELS[1:]):
        for condition in CONDITIONS:
            adjacent[f"{condition}: {b} - {a}"] = public(summarize(people[b, condition] - people[a, condition], idx))
    size["adjacent_differences"] = adjacent
    result["size_comparisons"] = size

    # A5: per task.
    result["tasks"] = task_block(data, idx)

    # A7: person-level consistency across models.
    corr = {}
    measures = {"P-E": lambda m: people[m, "personal"] - people[m, "empty"],
                "S-E": lambda m: people[m, "shuffled"] - people[m, "empty"],
                "P-S": lambda m: people[m, "personal"] - people[m, "shuffled"],
                "empty": lambda m: people[m, "empty"]}
    for name, get in measures.items():
        corr[name] = {}
        for i, a in enumerate(MODELS):
            for b in MODELS[i + 1:]:
                va, vb = get(a), get(b)
                r = float(np.corrcoef(va, vb)[0, 1])
                low, high = np.quantile(correlation_draws(va, vb, idx), [0.025, 0.975])
                corr[name][f"{a} vs {b}"] = {"r": r, "ci95": [float(low), float(high)]}
    corr["caveat"] = ("All four models share one stranger map, so a recipient paired with an unusually harmful "
                      "donor has a high personal-minus-shuffled in every model without any identity signal.")
    result["person_correlations"] = corr

    # A8: 8B hardware split (stratified bootstrap within each group).
    result["hardware_8b"] = hardware_block(data)

    # A9: output validity.
    result["validity"] = {f"{m} {c}": {k: v for k, v in data["coverage"][m, c].items()}
                          for m in MODELS for c in CONDITIONS}
    return result


def size_block(per_person: np.ndarray, x: np.ndarray, idx: np.ndarray) -> dict:
    """per_person: [4 models, 200 people] -> 8B-0.6B, slope on log10 params, equal-weight mean."""
    model_draws = per_person[:, idx].mean(axis=2) * 100  # [4, N_BOOT]
    means = per_person.mean(axis=1) * 100
    slope_draws = slope(x, model_draws.T)
    return {
        "model_means": dict(zip(MODELS, map(float, means))),
        "8B_minus_0.6B": public(summarize(per_person[3] - per_person[0], idx)),
        "slope_per_decade_params": {"estimate": float(slope(x, means)),
                                    "ci95": [float(v) for v in np.quantile(slope_draws, [0.025, 0.975])]},
        "equal_weight_mean": public(summarize(per_person.mean(axis=0), idx)),
    }


def task_block(data, idx):
    tasks = data["tasks"]
    names = list(tasks[MODELS[0], "empty"].columns)
    rows, robustness = [], {}
    for model in MODELS:
        frames = {c: tasks[model, c].to_numpy(float) for c in CONDITIONS}
        for name, (left, right) in CONTRASTS.items():
            delta = frames[left] - frames[right]  # [200, 17]
            task_means = 100 * delta.mean(axis=0)
            draws = 100 * delta[idx].mean(axis=1)  # [N_BOOT, 17]
            low, high = np.quantile(draws, [0.025, 0.975], axis=0)
            for t, task in enumerate(names):
                rows.append({"model": model, "contrast": name, "task": task,
                             "single_field": task in SINGLE_FIELD_TASKS, "n_fields": int(data["fields"][task]),
                             "estimate": float(task_means[t]), "ci_low": float(low[t]), "ci_high": float(high[t])})
            if name == "P-S":
                total = task_means.sum()
                dropped = (total - task_means) / 16
                robustness[model] = {"overall": float(total / 17), "positive_tasks": int((task_means > 0).sum()),
                                     "drop_one_min": float(dropped.min()),
                                     "drop_one_min_task": names[int(dropped.argmin())],
                                     "largest_task": names[int(task_means.argmax())],
                                     "largest_task_effect": float(task_means.max())}
        for condition in CONDITIONS:
            for t, task in enumerate(names):
                rows.append({"model": model, "contrast": f"mean:{condition}", "task": task,
                             "single_field": task in SINGLE_FIELD_TASKS, "n_fields": int(data["fields"][task]),
                             "estimate": float(100 * frames[condition][:, t].mean()), "ci_low": None, "ci_high": None})
    return {"rows": rows, "identity_robustness": robustness}


def hardware_block(data):
    people, flag = data["people"], data["new_8b"]
    rng = np.random.default_rng(SEED)
    groups = {"A100-80GB (n=45)": np.flatnonzero(flag), "A100-40GB (n=155)": np.flatnonzero(~flag)}
    draws = {g: [] for g in groups}
    block = {}
    for name, (left, right) in (("P-S", ("personal", "shuffled")), ("P-E", ("personal", "empty"))):
        delta = people["Qwen3-8B", left] - people["Qwen3-8B", right]
        group_draws = {}
        for group, members in groups.items():
            sample = rng.integers(0, len(members), size=(N_BOOT, len(members)))
            group_draws[group] = 100 * delta[members][sample].mean(axis=1)
        diff = group_draws["A100-80GB (n=45)"] - group_draws["A100-40GB (n=155)"]
        block[name] = {
            **{group: {"estimate": float(100 * delta[members].mean()),
                       "ci95": [float(v) for v in np.quantile(group_draws[group], [0.025, 0.975])]}
               for group, members in groups.items()},
            "difference_80_minus_40": {"estimate": float(100 * (delta[groups["A100-80GB (n=45)"]].mean()
                                                                - delta[groups["A100-40GB (n=155)"]].mean())),
                                       "ci95": [float(v) for v in np.quantile(diff, [0.025, 0.975])]},
        }
    block["note"] = "Adapters for 45 people were trained on the A100 80GB; all 8B generation ran on the 80GB GPU."
    return block


# --------------------------------------------------------------------------- tables and figures

def write_tables(result):
    tables = OUT / "tables"
    tables.mkdir(exist_ok=True)
    rows = []
    for model in MODELS:
        for condition in CONDITIONS:
            s = result["condition_scores"][model][condition]
            rows.append({"model": model, "condition": condition, "score": s["estimate"], "ci_low": s["ci95"][0],
                         "ci_high": s["ci95"][1], "relative_to_human": s["relative_to_human"]["estimate"],
                         "minus_lookup": s["minus_lookup"]["estimate"],
                         "minus_lookup_ci_low": s["minus_lookup"]["ci95"][0],
                         "minus_lookup_ci_high": s["minus_lookup"]["ci95"][1]})
    pd.DataFrame(rows).to_csv(tables / "condition_scores.csv", index=False)
    rows = []
    for model in MODELS:
        for name in CONTRASTS:
            s = result["contrasts"][model][name]
            rows.append({"model": model, "contrast": name, "label": CONTRAST_LABELS[name], "estimate": s["estimate"],
                         "ci_low": s["ci95"][0], "ci_high": s["ci95"][1], "p_boot": s["p_boot_two_sided"],
                         "holm_p": result["holm_primary"]["holm_adjusted"].get(model) if name == "P-S" else None})
    pd.DataFrame(rows).to_csv(tables / "contrasts.csv", index=False)
    pd.DataFrame(result["tasks"]["rows"]).to_csv(tables / "task_effects.csv", index=False)
    rows = [{"measure": measure, "pair": pair, **values} for measure, pairs in result["person_correlations"].items()
            if isinstance(pairs, dict) for pair, values in pairs.items()]
    pd.DataFrame(rows).to_csv(tables / "person_correlations.csv", index=False)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9a9994")
    ax.tick_params(colors="#52514e", labelsize=9)
    ax.grid(axis="y", color="#e6e5e1", linewidth=0.8)
    ax.set_axisbelow(True)


def figures(result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
                         "axes.titleweight": "bold", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                         "text.color": "#0b0b0b", "axes.labelcolor": "#52514e"})
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)
    x = np.array([PARAMS_B[m] for m in MODELS])
    ticks = [f"{PARAMS_B[m]:g}B" for m in MODELS]
    series = {"empty": ("#2a78d6", "o", 0.94), "personal": ("#eb6834", "s", 1.0), "shuffled": ("#1baf7a", "^", 1.06)}

    # Figure 1: scores by size.
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    style(ax)
    for value, label, ls in ((result["human_retest"]["estimate"], "Human retest", (0, (5, 3))),
                             (result["lookup_baseline"]["estimate"], "Most-common-answer baseline", (0, (1, 2)))):
        ax.axhline(value, color="#52514e", linewidth=1.2, linestyle=ls)
        ax.text(0.5, value + 0.5, f"{label} {value:.1f}", color="#52514e", fontsize=8.5, va="bottom")
    ends = {}
    for condition, (color, marker, shift) in series.items():
        s = [result["condition_scores"][m][condition] for m in MODELS]
        y = np.array([v["estimate"] for v in s])
        err = np.array([[v["estimate"] - v["ci95"][0] for v in s], [v["ci95"][1] - v["estimate"] for v in s]])
        ax.plot(x * shift, y, color=color, linewidth=2, label=LABELS[condition], zorder=3)
        ax.errorbar(x * shift, y, yerr=err, fmt=marker, color=color, markersize=6, elinewidth=1.6, capsize=0,
                    markeredgecolor="#fcfcfb", markeredgewidth=1.2, zorder=4)
        ends[condition] = y[-1]
    # Direct end labels, spread so they never overlap (minimum 1.4 points apart).
    placed, previous = {}, None
    for condition in sorted(ends, key=ends.get, reverse=True):
        y = ends[condition] if previous is None else min(ends[condition], previous - 1.4)
        placed[condition], previous = y, y
    for condition, y in placed.items():
        ax.text(x[-1] * 1.18, y, LABELS[condition], color="#0b0b0b", fontsize=8.5, va="center")
    ax.set_xscale("log")
    ax.set_xticks(x, ticks)
    ax.minorticks_off()
    ax.set_xlim(0.45, 22)
    ax.set_ylim(54, 86)
    ax.set_xlabel("Qwen3 model size (parameters, log scale)")
    ax.set_ylabel("Benchmark score (v6, 0-100)")
    ax.set_title("Benchmark score by model size and condition (n = 200, 95% CI)", loc="left")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(folder / "fig1_scores_by_size.png", dpi=200)
    plt.close(fig)

    # Figure 2: contrasts by size, small multiples.
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6), sharey=True)
    for ax, name in zip(axes, ("P-S", "S-E", "P-E")):
        style(ax)
        s = [result["contrasts"][m][name] for m in MODELS]
        y = np.array([v["estimate"] for v in s])
        err = np.array([[v["estimate"] - v["ci95"][0] for v in s], [v["ci95"][1] - v["estimate"] for v in s]])
        ax.axhline(0, color="#52514e", linewidth=1)
        ax.errorbar(range(4), y, yerr=err, fmt="o", color="#2a78d6", markersize=6, elinewidth=1.4, capsize=0,
                    markeredgecolor="#fcfcfb", markeredgewidth=1.2)
        for i, v in enumerate(y):
            ax.text(i + 0.12, v, f"{v:+.2f}", fontsize=8, color="#52514e", va="center")
        ax.set_xticks(range(4), ticks)
        ax.set_xlim(-0.4, 3.6)
        ax.set_title(PANEL_TITLES[name], loc="left", fontsize=9.5)
    axes[0].set_ylabel("Difference (percentage points)")
    fig.suptitle("Paired condition differences by model size (n = 200, 95% CI)", x=0.01, ha="left",
                 fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(folder / "fig2_contrasts_by_size.png", dpi=200)
    plt.close(fig)

    # Figure 3: per-task identity effect heatmap.
    frame = pd.DataFrame(result["tasks"]["rows"])
    frame = frame[frame.contrast == "P-S"].pivot(index="task", columns="model", values="estimate")[MODELS]
    order = frame.mean(axis=1).sort_values(ascending=False).index
    frame = frame.loc[order]
    limit = float(np.ceil(np.abs(frame.to_numpy()).max()))
    cmap = LinearSegmentedColormap.from_list("div", ["#b3302f", "#e34948", "#f0efec", "#2a78d6", "#1c5cab"])
    fig, ax = plt.subplots(figsize=(5.6, 6.2))
    image = ax.imshow(frame.to_numpy(), cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(4), ticks)
    ax.set_yticks(range(len(order)), [f"{t}*" if t in SINGLE_FIELD_TASKS else t for t in order])
    ax.tick_params(length=0, labelsize=8.5, colors="#0b0b0b")
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 4), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
    ax.grid(which="minor", color="#fcfcfb", linewidth=2)
    ax.tick_params(which="minor", length=0)
    bar = fig.colorbar(image, ax=ax, fraction=0.05, pad=0.03)
    bar.set_label("Own - stranger adapter (pp)", color="#52514e")
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, colors="#52514e")
    ax.set_title("Identity effect by task and model size", loc="left")
    fig.text(0.01, 0.01, "* one scored field per person: a single person moves the task mean by up to 0.5 pp",
             fontsize=7.5, color="#52514e")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(folder / "fig3_task_identity_heatmap.png", dpi=200)
    plt.close(fig)


def main():
    data = load()
    idx = bootstrap_indices(len(data["pids"]))
    gate = reproduce_registered(data, idx)
    print(json.dumps({"gate": "registered results reproduced", "checks": len(gate["reproduced"])}), flush=True)
    result = analyze(data, idx)
    result = {"study": "lora-cross-model-analysis-001", "status": "post hoc; see protocol.json",
              "n": len(data["pids"]), "gate": gate, **result}
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    write_tables(result)
    figures(result)
    print(json.dumps({"stage": "complete", "outputs": str(OUT.relative_to(ROOT))}), flush=True)


if __name__ == "__main__":
    main()

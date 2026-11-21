#!/usr/bin/env python3
"""Reproducible supplementary analysis of frozen, exported LoRA score tables.

Run: python3 outputs/lora-final-analysis-20261115/participant_secondary_analysis.py
Only the JSON beside this script is written. No model, raw dataset, grader, or
training code is imported or changed. All bootstrap draws resample participants
in the original pids.json order, conditional on the frozen seed and donor map.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODELS = ("0.6B", "1.7B", "4B", "8B")
CONDITIONS = ("empty", "personal", "shuffled")
CONTRASTS = (("personal", "shuffled"), ("personal", "empty"), ("shuffled", "empty"))
SEED, N_BOOT, BATCH = 42, 100_000, 1000


def sha(value):
    return hashlib.sha256(value).hexdigest()


def read_json(name):
    return json.loads((HERE / name).read_text())


def csv(content):
    # Matches the original comparison implementation's pandas CSV parsing.
    return pd.read_csv(io.StringIO(content), dtype={"pid": str})


def close(left, right, label, tol=1e-12):
    if not np.allclose(left, right, atol=tol, rtol=0):
        raise AssertionError(f"Mismatch: {label}")


def bootstrap(arrays, n_boot=N_BOOT):
    """One common iid participant resample per replicate; bounded batch RAM.

    Each individual array is reduced along a contiguous participant dimension,
    matching the frozen scalar bootstrap arithmetic and RNG sequence. The first
    10,000 replicates therefore reproduce the original pointwise intervals.
    """
    n = len(next(iter(arrays.values())))
    assert all(np.asarray(v).shape == (n,) and np.isfinite(v).all() for v in arrays.values())
    rng = np.random.default_rng(SEED)
    out = {key: np.empty(n_boot) for key in arrays}
    for start in range(0, n_boot, BATCH):
        stop = min(start + BATCH, n_boot)
        idx = rng.integers(0, n, size=(stop - start, n))
        for key, values in arrays.items():
            out[key][start:stop] = values[idx].mean(axis=1)
    return out


def ci(draws, confidence=.95):
    alpha = (1 - confidence) / 2
    quantiles = [.025, .975] if confidence == .95 else [alpha, 1 - alpha]
    return (100 * np.quantile(draws, quantiles)).tolist()


def descriptives(values):
    ordered = np.sort(values)
    tol = 1e-12
    return {
        "n": len(values), "mean_pp": float(100 * values.mean()),
        "median_pp": float(100 * np.median(values)),
        "sample_sd_pp": float(100 * np.std(values, ddof=1)),
        "wins": int((values > tol).sum()), "ties": int((np.abs(values) <= tol).sum()),
        "losses": int((values < -tol).sum()), "tie_tolerance_accuracy": tol,
        "trimmed_mean_pp": {str(p): float(100 * ordered[int(len(values)*p):len(values)-int(len(values)*p)].mean())
                            for p in (.05, .10, .20)},
    }


def main():
    pids = list(map(str, read_json("pids.json")))
    assert len(pids) == len(set(pids)) == 200
    protocol, summary = read_json("final_protocol.json"), read_json("final_summary.json")
    assert pids == protocol["evaluation_pids"]
    assert set(protocol["donor_map"]) == set(protocol["donor_map"].values()) == set(pids)
    assert all(k != v for k, v in protocol["donor_map"].items())
    assert summary["status"] == "complete" and summary["final_test_evaluation_complete"]
    assert summary["completed_targets"] == summary["expected_targets"] == 800
    source, additional = read_json("source_tables.json"), read_json("additional_sources.json")
    assert len(source) == 36
    records = {}
    for record in source + additional:
        key = (record["model"], record["condition"], record["name"])
        assert key not in records, f"Duplicate source {key}"
        records[key] = record
    verified = []
    for record in source + additional:
        if record["name"] == "score_complete.json":
            continue
        key = (record["model"], record["condition"], "score_complete.json")
        marker = json.loads(records[key]["content"])
        digest = sha(record["content"].encode())
        assert marker["files"][record["name"]] == digest, f"Frozen marker hash mismatch: {key} {record['name']}"
        verified.append({"model": record["model"], "condition": record["condition"],
                         "name": record["name"], "drive_id": record["id"], "sha256": digest})

    people, tasks, coverage, means, reference_human, reference_fields, task_names = {}, {}, [], [], None, None, None
    for model in MODELS:
        experiment_hashes = set()
        for condition in CONDITIONS:
            def get(name):
                return records[(model, condition, name)]["content"]
            participant = csv(get("participant_summary.csv")).set_index("pid")
            assert len(participant) == 200 and participant.index.is_unique and set(participant.index) == set(pids)
            participant = participant.loc[pids]
            assert (participant.condition == "lora_" + condition).all()
            assert (participant.n_tasks == 17).all()
            assert np.isfinite(participant[["model_accuracy", "human_accuracy"]]).all().all()
            assert ((participant[["model_accuracy", "human_accuracy"]] >= 0) &
                    (participant[["model_accuracy", "human_accuracy"]] <= 1)).all().all()
            human = participant.human_accuracy.to_numpy()
            expected = participant.expected_fields.to_numpy()
            if reference_human is None:
                reference_human, reference_fields = human, expected
            assert np.array_equal(human, reference_human)
            assert np.array_equal(expected, reference_fields)
            task = csv(get("task_summary.csv")).set_index("task")
            assert len(task) == 17 and task.index.is_unique and (task.participants == 200).all()
            names = sorted(task.index)
            if task_names is None:
                task_names = names
            assert names == task_names
            task = task.loc[task_names]
            close(task.model_accuracy.mean(), participant.model_accuracy.mean(), "equal-task model mean")
            close(task.human_accuracy.mean(), human.mean(), "equal-task human mean")
            if tasks:
                close(task.human_accuracy.to_numpy(), next(iter(tasks.values())).human_accuracy.to_numpy(), "task human equality")
            meta = json.loads(get("experiment_metadata.json"))
            assert meta["n_participants"] == 200 and meta["scoring_version"] == "corrected_official_anchor_pooling_parser_v6"
            close(meta["mean_model_accuracy"], participant.model_accuracy.mean(), "metadata model mean")
            close(meta["mean_human_accuracy"], human.mean(), "metadata human mean")
            close(summary["evaluations"]["Qwen/Qwen3-" + model]["report"]["conditions"][condition],
                  100 * participant.model_accuracy.mean(), "reported model mean")
            audit = {key: int(participant[key].sum()) for key in
                     ("expected_fields", "predicted_fields", "missing_fields", "extra_fields", "invalid_question_objects")}
            audit["participants_with_missing_fields"] = int((participant.missing_fields > 0).sum())
            audit["participants_with_invalid_question_objects"] = int((participant.invalid_question_objects > 0).sum())
            assert audit["invalid_question_objects"] == meta["coverage"]["invalid_question_objects"]
            assert audit["participants_with_missing_fields"] == meta["coverage"]["participants_with_missing_fields"]
            assert audit["expected_fields"] == 19192 and audit["extra_fields"] == 0
            assert audit["predicted_fields"] + audit["missing_fields"] == audit["expected_fields"]
            assert meta["coverage"]["scored_fields"] == 18792
            assert audit["expected_fields"] - meta["coverage"]["scored_fields"] == 2 * 200
            marker = json.loads(get("score_complete.json"))
            assert marker["condition"] == condition
            experiment_hashes.add(marker["experiment_sha256"])
            coverage.append({"model": model, "condition": condition, **audit,
                             "metadata_coverage": meta["coverage"]})
            means.append({"model": model, "condition": condition,
                          "mean_model_percent": float(100 * participant.model_accuracy.mean()),
                          "mean_human_percent": float(100 * human.mean())})
            people[(model, condition)], tasks[(model, condition)] = participant, task
        assert len(experiment_hashes) == 1
    close(reference_human.mean() * 100, 82.03109150326797, "expected human benchmark")

    arrays = {}
    for model in MODELS:
        for left, right in CONTRASTS:
            arrays[(model, left, right)] = (people[(model, left)].model_accuracy - people[(model, right)].model_accuracy).to_numpy()
    for smaller in MODELS[:-1]:
        arrays[("8B-minus-" + smaller, "identity", "identity")] = arrays[("8B", "personal", "shuffled")] - arrays[(smaller, "personal", "shuffled")]

    # Full per-participant task rows are available only for 8B.
    task_matrices, human_task = {}, None
    for condition in CONDITIONS:
        table = csv(records[("8B", condition, "all_participant_task_scores.csv")]["content"])
        assert len(table) == 3400 and not table.duplicated(["pid", "task"]).any()
        assert set(table.pid) == set(pids) and set(table.task) == set(task_names)
        matrix = table.pivot(index="pid", columns="task", values="model_accuracy").loc[pids, task_names]
        assert np.isfinite(matrix).all().all()
        close(matrix.mean(axis=1), people[("8B", condition)].model_accuracy, "8B participant task reconstruction")
        close(matrix.mean(axis=0), tasks[("8B", condition)].model_accuracy, "8B task mean reconstruction")
        current_human = table.pivot(index="pid", columns="task", values="human_accuracy").loc[pids, task_names].to_numpy()
        if human_task is None:
            human_task = current_human
        assert np.array_equal(human_task, current_human)
        task_matrices[condition] = matrix.to_numpy()
    task_delta = task_matrices["personal"] - task_matrices["shuffled"]
    for index, task in enumerate(task_names):
        arrays[("8B-task", task, "identity")] = task_delta[:, index]
        arrays[("8B-omit-task", task, "identity")] = np.delete(task_delta, index, axis=1).mean(axis=1)

    draws = bootstrap(arrays)
    comparisons, reproduction, primary, exploratory = [], [], [], []
    for model in MODELS:
        report = summary["evaluations"]["Qwen/Qwen3-" + model]["report"]
        for left, right in CONTRASTS:
            key = (model, left, right)
            row = {"model": model, "left": left, "right": right, **descriptives(arrays[key]),
                   "ci95_10000_pp": ci(draws[key][:10000]), "ci95_100000_pp": ci(draws[key])}
            comparisons.append(row)
            if left == "personal":
                original = next(x for x in report["paired_contrasts"] if x["left"] == left and x["right"] == right)
                recomputed = [row["mean_pp"], *row["ci95_10000_pp"]]
                published = [original["delta_pp"], original["ci95_low_pp"], original["ci95_high_pp"]]
                close(recomputed, published, "frozen paired interval")
                reproduction.append({"model": model, "contrast": f"{left}-minus-{right}",
                                     "recomputed": recomputed, "reported": published,
                                     "max_absolute_error_pp": float(np.max(np.abs(np.array(recomputed)-published)))})
            if (left, right) == ("personal", "shuffled"):
                primary.append({"model": model, "mean_pp": row["mean_pp"],
                                "bonferroni_four_contrasts_ci98_75_10000_pp": ci(draws[key][:10000], .9875),
                                "bonferroni_four_contrasts_ci98_75_100000_pp": ci(draws[key], .9875)})
    assert len(reproduction) == 8
    for smaller in MODELS[:-1]:
        key = ("8B-minus-" + smaller, "identity", "identity")
        exploratory.append({"contrast": f"(8B personal-shuffled)-({smaller} personal-shuffled)",
                            **descriptives(arrays[key]), "ci95_10000_pp": ci(draws[key][:10000]),
                            "ci95_100000_pp": ci(draws[key])})

    task_descriptives = []
    for model in MODELS:
        for task in task_names:
            condition_means = {c: float(100 * tasks[(model, c)].loc[task, "model_accuracy"]) for c in CONDITIONS}
            task_descriptives.append({"model": model, "task": task, "condition_mean_percent": condition_means,
                                     "personal_minus_shuffled_pp": condition_means["personal"]-condition_means["shuffled"],
                                     "personal_minus_empty_pp": condition_means["personal"]-condition_means["empty"],
                                     "shuffled_minus_empty_pp": condition_means["shuffled"]-condition_means["empty"]})
    task_exploratory, leave_out = [], []
    for task in task_names:
        key = ("8B-task", task, "identity")
        row = {"task": task, **descriptives(arrays[key]), "ci95_100000_pp": ci(draws[key])}
        row["contribution_to_17_task_mean_pp"] = row["mean_pp"] / 17
        task_exploratory.append(row)
        omitted = ("8B-omit-task", task, "identity")
        leave_out.append({"omitted_task": task, "mean_of_remaining_16_tasks_pp": float(100*arrays[omitted].mean()),
                          "ci95_100000_pp": ci(draws[omitted])})
    clean = (people[("8B", "personal")].missing_fields.to_numpy() == 0) & (people[("8B", "shuffled")].missing_fields.to_numpy() == 0)
    missing_bound = sum(people[("8B", c)].missing_fields.sum() for c in ("personal", "shuffled")) * 100 / (200 * 17)
    migration = read_json("migration.json")
    assert sha((HERE/"migration.json").read_bytes()) == summary["hardware_migration_sha256"]
    new_pids = set(map(str, migration["new_target_pids"]))
    assert len(new_pids) == 45 and new_pids <= set(pids)
    old_paths = {"Qwen3-8B/adapters/personal/" + pid for pid in set(pids) - new_pids}
    actual_old_paths = {key for key in migration["baseline_fits"] if key.startswith("Qwen3-8B/")}
    assert actual_old_paths == old_paths and len(old_paths) == 155
    hardware_groups = []
    for own_gpu in (40, 80):
        for donor_gpu in (40, 80):
            mask = np.array([((80 if pid in new_pids else 40) == own_gpu and
                              (80 if protocol["donor_map"][pid] in new_pids else 40) == donor_gpu) for pid in pids])
            values = arrays[("8B", "personal", "shuffled")][mask]
            group = {"own_training_gpu_gb": own_gpu, "stranger_training_gpu_gb": donor_gpu,
                     **descriptives(values)}
            if own_gpu == donor_gpu == 40:
                group["exploratory_ci95_100000_pp"] = ci(bootstrap({"value": values})["value"])
            hardware_groups.append(group)
    assert sum(g["n"] for g in hardware_groups) == 200
    close(sum(g["n"]*g["mean_pp"] for g in hardware_groups)/200,
          100*arrays[("8B", "personal", "shuffled")].mean(), "hardware group mean reconstruction")
    output = {
        "schema_version": 1,
        "analysis_status": "supplementary_post_hoc_conditional_on_fixed_training_seed_and_donor_permutation",
        "source_sha256": {name: sha((HERE/name).read_bytes()) for name in
                          ("source_tables.json", "additional_sources.json", "pids.json", "final_summary.json", "final_protocol.json", "migration.json")},
        "script_sha256": sha(Path(__file__).read_bytes()),
        "software": {"numpy": np.__version__, "pandas": pd.__version__},
        "methods": {
            "unit": "participant", "n": 200, "tasks": 17, "participant_order": "pids.json exactly, not CSV row order",
            "bootstrap": "paired percentile bootstrap; same participant indices across every condition, model and task",
            "seed": SEED, "original_replicates": 10000, "supplementary_replicates": N_BOOT, "batch_size": BATCH,
            "trimmed_means": "Descriptive symmetric removal of 5%, 10% or 20% of participant deltas from EACH tail; no CIs",
            "multiplicity": "Supplementary Bonferroni sensitivity: four primary identity contrasts, 98.75% marginal percentile CIs; 100k draws improve tail Monte Carlo precision. Does not retroactively preregister the correction.",
            "exploratory": "Three direct 8B-minus-smaller identity contrasts and 17 8B task contrasts are post hoc and pointwise, without multiplicity adjustment. Task leave-out checks also post hoc.",
            "inference_limits": "Conditional on these trained adapters, one training seed, one frozen stranger permutation and the registered 200-person sample. Does not quantify training/donor-assignment variability, establish a monotonic size trend, or establish equivalence from intervals crossing zero. Linked use of participants as stranger donors is not modeled by this participant bootstrap.",
            "grader_scope": "Imported existing frozen-v6 scores, not regraded. Missing predictions retain original zero-credit treatment. The 400 expected-but-unscored fields are two anchor comparison MCs per person.",
        },
        "source_hash_audit": {"verified_tables": len(verified), "records": verified,
                              "note": "Exported content bytes match corresponding score_complete file hashes. Raw generation files and unprovided field-score files were not independently fetched or revalidated here."},
        "cohort_audit": {"participants": 200, "unique_exact_ids_all_conditions": True,
                         "human_scores_identical_all_conditions_and_models": True,
                         "tasks_per_person": 17, "human_retest_percent": float(100*reference_human.mean())},
        "condition_means": means, "coverage_audit": coverage,
        "reproduced_eight_reported_contrasts": reproduction,
        "paired_contrasts": comparisons, "primary_four_model_bonferroni_sensitivity": primary,
        "exploratory_8B_minus_smaller_identity_contrasts": exploratory,
        "all_model_task_descriptives": task_descriptives,
        "exploratory_8B_task_identity": sorted(task_exploratory, key=lambda x: -x["mean_pp"]),
        "exploratory_8B_leave_one_task_out": leave_out,
        "exploratory_8B_training_hardware_groups": {
            "groups": hardware_groups,
            "interpretation": "Post hoc descriptive sensitivity only. Training GPU assignment followed interruption and participant order, not random assignment; recipients/donors differ between groups. All 8B generation conditions used A100 80GB. Group differences cannot identify a hardware effect.",
            "migration_manifest_hash_matches_summary": True,
        },
        "8B_missing_prediction_sensitivity": {
            "participants_without_missing_fields_in_either_adapter_condition": int(clean.sum()),
            "clean_only_identity_mean_pp": float(100*arrays[("8B", "personal", "shuffled")][clean].mean()),
            "maximum_absolute_mean_shift_if_all_four_missing_fields_corrected_pp": float(missing_bound),
            "bound_reason": "Conservative score-range bound: one field changes at most its one task score by 1; equal weighting across 17 tasks and 200 people. Four missing fields total across personal/shuffled. Does not bound undetected valid-but-wrong responses.",
            "interpretation": "Descriptive sensitivity; neither excludes failures from the primary analysis nor changes any response/parser.",
        },
        "protocol_deviations": summary["deviations"],
    }
    destination = HERE / "participant_secondary_analysis.json"
    destination.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(destination), "reproduced_intervals": 8,
                      "max_reproduction_error_pp": max(r["max_absolute_error_pp"] for r in reproduction),
                      "primary_sensitivity": primary, "direct_size_contrasts": exploratory,
                      "8B_missing_prediction_sensitivity": output["8B_missing_prediction_sensitivity"]}, indent=2))


if __name__ == "__main__":
    main()

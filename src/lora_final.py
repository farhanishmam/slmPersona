"""Frozen 200-person LoRA evaluation: personal training, matched controls, v6 scoring.

This is a fresh evaluation campaign. It never reuses development adapters or
selects settings using final-cohort losses. A wall budget stops between fits or
generation requests; existing compatible outputs are verified before reuse.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from src import lora_data, lora_development as development, lora_eval, lora_train

STUDY = "lora-final-paper-holdout-n200-001"
DEVELOPMENT_STUDY = "lora-development-independent-001"
CONDITIONS = ["empty", "personal", "shuffled"]
RECIPES = {
    "Qwen/Qwen3-0.6B": (3, 2e-4),
    "Qwen/Qwen3-1.7B": (3, 4e-4),
    "Qwen/Qwen3-4B": (3, 4e-4),
    "Qwen/Qwen3-8B": (3, 4e-4),
}
write_json = development.write_json
freeze_json = development.freeze_json


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def lock_path(campaign: Path) -> Path:
    name = hashlib.sha256(str(Path(campaign).resolve()).encode()).hexdigest()
    return Path(tempfile.gettempdir()) / f"lora-final-{name}.lock"


def unique_pids(document, name, count):
    pids = document.get(name)
    if (not isinstance(pids, list) or len(pids) != count
            or any(not isinstance(pid, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", pid) for pid in pids)
            or len(set(pids)) != count):
        raise ValueError(f"{name} must contain {count} unique safe participant IDs")
    return pids


def validate_cohort(cohort, manifest, protocol, paper, study):
    """Reconstruct the registered sampling frame without inspecting outcomes."""
    if (cohort.get("schema_version") != 1 or cohort.get("study") != study
            or cohort.get("selection_namespace") != study or cohort.get("seed") != 42
            or cohort.get("selection_method") != "sha256_namespace_seed_pid_v1"
            or cohort.get("cohort_role") != "evaluation" or cohort.get("conditions") != CONDITIONS):
        raise ValueError("Unknown final cohort identity, selection method or conditions")
    if cohort.get("dataset_revision") != manifest.get("dataset_revision") or manifest.get("dataset_revision") != lora_data.DATASET_REVISION:
        raise ValueError("Final cohort must use the pinned dataset revision")
    people = [str(pid) for split in manifest["splits"].values() for pid in split]
    known = set(people)
    if len(people) != 2058 or len(known) != 2058:
        raise ValueError("Dataset splits must partition 2,058 people")
    paper_ids = unique_pids(paper, "pids", 200)
    paper_hash = hashlib.sha256(json.dumps(
        {k: v for k, v in paper.items() if k != "payload_sha256_without_hash_field"},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    if (paper_hash != development.PAPER_COHORT_PAYLOAD_SHA256
            or paper.get("payload_sha256_without_hash_field") != paper_hash
            or cohort.get("paper_cohort_payload_sha256") != paper_hash
            or paper.get("dataset_revision") != lora_data.DATASET_REVISION):
        raise ValueError("Paper development cohort payload mismatch")
    tuning = set(protocol["cohort"]["exclude_from_final_lora_evaluation"])
    excluded = set(paper_ids) | tuning
    eligible = known - excluded
    pids = unique_pids(cohort, "evaluation_pids", 200)
    if (set(unique_pids(cohort, "paper_development_pids", 200)) != set(paper_ids)
            or set(unique_pids(cohort, "prior_lora_tuning_pids", 84)) != tuning
            or set(unique_pids(cohort, "excluded_pids", 278)) != excluded
            or set(unique_pids(cohort, "eligible_pids", 1780)) != eligible
            or not excluded <= known or set(pids) & excluded):
        raise ValueError("Final cohort exclusions or sampling frame differ from recorded development")
    ranked = sorted(eligible, key=lambda pid: (hashlib.sha256(f"{study}:42:{pid}".encode()).hexdigest(), pid))
    if pids != sorted(ranked[:200]):
        raise ValueError("Final participant selection differs from the registered outcome-independent rule")
    return pids


def selected_models(protocol, summary, progress):
    models = protocol.get("models", [])
    if [m.get("model") for m in models] != list(RECIPES):
        raise ValueError("Development model roster differs from the four registered models")
    if any(not re.fullmatch(r"[a-f0-9]{40}", m.get("revision", "")) for m in models):
        raise ValueError("Model revisions must be immutable commit SHAs")
    pids = unique_pids(protocol["cohort"], "new_development_pids", 20)
    trials = protocol.get("trials")
    if trials != development.TRIALS:
        raise ValueError("Development candidate settings changed")
    registered = {development.job_key(job): job for job in development.job_grid(models, pids, trials)}
    for row in progress:
        job = registered.get(development.job_key(row))
        if job is None or any(row.get(key) != value for key, value in job.items()):
            raise ValueError("Development fit identity or hyperparameters differ from its protocol")
    rebuilt = development.summarize(progress, models, pids, trials)
    if (summary.get("status") != "complete" or summary.get("completed_targets") != 240
            or summary.get("expected_targets") != 240 or summary.get("final_test_evaluated") is not False
            or summary.get("candidates") != rebuilt["candidates"]
            or summary.get("development_recommendations") != rebuilt["development_recommendations"]):
        raise ValueError("Development summary is incomplete or differs from the 240 recorded fits")
    winners = {r["model"]: r for r in rebuilt["development_recommendations"]}
    chosen = []
    for model in models:
        recipe = winners[model["model"]]
        if (recipe["epochs"], recipe["learning_rate"]) != RECIPES[model["model"]]:
            raise ValueError("Development winner differs from the approved final recipe")
        chosen.append({**model, "epochs": recipe["epochs"], "learning_rate": recipe["learning_rate"]})
    return chosen


def prepare_campaign(base: Path, campaign: Path, cohort_path: Path, development_protocol: Path):
    old_campaign = base / DEVELOPMENT_STUDY
    supplied = json.loads(development_protocol.read_text())
    original_protocol_path = old_campaign / "development_protocol.json"
    protocol = json.loads(original_protocol_path.read_text())
    if supplied != protocol:
        raise ValueError("Supplied development protocol differs from the completed campaign")
    cohort = json.loads(cohort_path.read_text())
    original_manifest_path = old_campaign / "bundle/manifest.json"
    original = lora_data.load_manifest(old_campaign / "bundle")
    paper_path = cohort_path.parent / "layer_selection_cohort_n200_seed42.json"
    paper = json.loads(paper_path.read_text())
    if (lora_data.hash_file(paper_path) != development.PAPER_COHORT_FILE_SHA256
            or cohort.get("paper_cohort_file_sha256") != development.PAPER_COHORT_FILE_SHA256
            or cohort.get("development_protocol_sha256") != lora_data.hash_file(development_protocol)
            or cohort.get("dataset_manifest_sha256") != lora_data.hash_file(original_manifest_path)
            or cohort.get("dataset_manifest_sha256") != protocol.get("bundle_sha256")):
        raise ValueError("Frozen cohort source file checksum mismatch")
    pids = validate_cohort(cohort, original, protocol, paper, campaign.name)
    summary_path, progress_path = old_campaign / "development_summary.json", old_campaign / "development_progress.json"
    models = selected_models(protocol, json.loads(summary_path.read_text()), json.loads(progress_path.read_text()))
    for model in models:
        record = json.loads((base / model["smoke_campaign"] / "model.json").read_text())
        if any(record[k] != model[k] for k in ("model", "revision")):
            raise ValueError("Frozen base model identity differs from its smoke campaign")
    raw = base / "lora-smoke-001/data/raw"
    wave_dir, mapping = raw / "wave_split/chunks", raw / "LLM_simulation_results/wave4_formatted_to_catalog_mapping.json"
    files = sorted(wave_dir.glob("*.parquet"))
    hashes = {str(path.resolve()): lora_data.hash_file(path) for path in files}
    if (not files or hashes != original["source_sha256"]
            or lora_data.verify_snapshot(wave_dir, hashes) != "snapshot_file_hashes" or not mapping.is_file()):
        raise ValueError("Original pinned dataset or scoring mapping unavailable/changed")
    freeze_json(campaign / "cohort.json", cohort)
    freeze_json(campaign / "personal_pids.json", pids)
    bundle = campaign / "bundle"
    if not bundle.exists():
        import pyarrow.parquet as pq
        columns = ["pid", "wave1_3_persona_json", "wave4_Q_wave1_3_A", "wave4_Q_wave4_A"]
        rows = [row for path in files for row in pq.read_table(path, columns=columns).to_pylist()]
        lora_data.prepare(rows, bundle, seed=42, personal_pids=pids, cohort_role="evaluation",
                          personal_only_evaluation=True, source_hashes=hashes,
                          source_revision_verified=True, source_revision_evidence="snapshot_file_hashes")
    manifest = lora_data.load_manifest(bundle)
    if (manifest.get("cohort_role") != "evaluation" or manifest["splits"] != original["splits"]
            or manifest["evaluation_pids"] != pids or manifest["source_sha256"] != hashes
            or not manifest.get("source_revision_verified")
            or manifest.get("allowed_conditions") != CONDITIONS or not (bundle / "eval/personas.json").is_file()):
        raise ValueError("Final bundle identity, registered cohort or condition boundary mismatch")
    for pid in pids:
        train, validation = [lora_data.read_jsonl(bundle / "personal" / pid / f"{split}.jsonl") for split in ("train", "validation")]
        lora_train.validate_rows(train, validation, manifest, "personal", pid)
    environment = lora_train.environment()
    if not environment["gpu"] or any("A100" not in gpu["name"] for gpu in environment["gpu"]):
        raise RuntimeError("Final campaign requires an A100 runtime")
    if any(environment[key] != protocol["environment"][key] for key in ("python", "packages")):
        raise ValueError("Final campaign must restore the development Python/package versions")
    source = json.loads((lora_train.ROOT / "SOURCE_MANIFEST.json").read_text())
    final_protocol = {
        "stage": "personal_lora_final_evaluation", "study": campaign.name, "models": models,
        "evaluation_pids": pids, "cohort_sha256": lora_data.hash_file(cohort_path),
        "development_protocol_sha256": lora_data.hash_file(development_protocol),
        "development_summary_sha256": lora_data.hash_file(summary_path),
        "development_progress_sha256": lora_data.hash_file(progress_path),
        "bundle_sha256": lora_data.hash_file(bundle / "manifest.json"), "mapping_sha256": lora_data.hash_file(mapping),
        "seed": 42, "rank": 8, "alpha": 16, "dropout": .05, "batch_size": 1,
        "gradient_accumulation": 8, "max_length": 8192, "save_steps": 25,
        "max_skip_fraction": 0, "dtype": "bfloat16", "conditions": CONDITIONS,
        "donor_map": lora_eval.derangement(pids, 42), "generation": "greedy, no thinking, frozen v6 per-question token budgets",
        "analysis": {
            "primary_contrast": "personal-minus-shuffled", "secondary_contrast": "personal-minus-empty",
            "unit": "participant", "confidence_level": .95, "bootstrap_samples": 10000,
            "bootstrap_seed": 42, "interval_scope": "pointwise", "multiplicity_correction": None,
            "model_reporting": "Report all four model sizes; no selection using final evaluation results",
            "pairing": "Same frozen participants and one frozen stranger-adapter permutation across every model",
        },
        "source_id": source["source_id"], "environment": environment,
        "source_sha256": lora_eval.source_hashes(), "benchmark_test_evaluation_enabled": True,
        "selection": "Recipes fixed from completed development; final support losses never select hyperparameters or checkpoints",
        "schedule": "Model size, then lexicographic participant ID; evaluate a model only after all 200 adapters validate",
        "deviations": ["Supervised personal LoRA extension of the original zero-shot protocol",
                       "A registered 200-person subset, not the full 1,858-person paper holdout",
                       "Independent 20-person LoRA development cohort; all recorded tuning participants excluded",
                       "Matched regenerated empty/personal/shuffled controls with the unchanged v6 grader",
                       "One seed; pointwise participant bootstrap intervals are not multiplicity-adjusted"],
    }
    freeze_json(campaign / "final_protocol.json", final_protocol)
    development.preflight_tokenization(base, campaign, bundle, models, pids)
    return {"bundle": bundle, "models": models, "pids": pids, "environment": environment,
            "wave_dir": wave_dir, "mapping": mapping, "protocol": final_protocol}


def evaluation_arguments(job, prepared, output, remaining_seconds):
    return ["--bundle", str(prepared["bundle"]), "--adapters", str(output / "adapters"),
            "--output", str(output / "evaluation"), "--model", job["model"], "--revision", job["revision"],
            "--wave-dir", str(prepared["wave_dir"]), "--mapping", str(prepared["mapping"]),
            "--conditions", *CONDITIONS, "--dtype", "bfloat16", "--max-context", "8192",
            "--max-wall-seconds", str(remaining_seconds)]


def run_campaign(base: Path, campaign: Path, cohort_path: Path, development_protocol: Path,
                 max_hours: float = 10, resume: bool = False, prepare_only: bool = False):
    started = time.monotonic()
    prepared = prepare_campaign(base, campaign, cohort_path, development_protocol)
    bundle, models, pids, environment = (prepared[key] for key in ("bundle", "models", "pids", "environment"))
    expected = len(models) * len(pids)
    print(f"Prepared frozen final cohort: {len(pids)} people; {len(models)} models; {expected} personal fits; conditions={CONDITIONS}", flush=True)
    if prepare_only:
        return
    progress, reports = [], {}

    def status(state, **extra):
        record = {"status": state, "pid": os.getpid(), "completed_targets": len(progress),
                  "expected_targets": expected, "completed_models": list(reports),
                  "updated_at": utcnow(), "max_wall_hours_this_invocation": max_hours, **extra}
        write_json(campaign / "runner_status.json", record)
        return record

    def finish(state):
        record = status(state)
        evaluated = any((campaign / m["model"].split("/")[-1] / "evaluation/experiment.json").is_file() for m in models)
        summary = {**record, "evaluations": reports, "final_test_evaluated": evaluated,
                   "final_test_evaluation_complete": state == "complete",
                   "note": "Final recipes remain frozen regardless of intermediate results.",
                   "analysis": prepared["protocol"]["analysis"],
                   "deviations": prepared["protocol"]["deviations"]}
        write_json(campaign / "final_summary.json", summary)
        print(json.dumps(summary), flush=True)
        return summary

    status("running", started_at=utcnow())
    for model in models:
        model_root = campaign / model["model"].split("/")[-1]
        child_env = dict(os.environ, HF_HOME=str(base / model["smoke_campaign"] / "hf-cache"), TOKENIZERS_PARALLELISM="false")
        for pid in pids:
            job = {**model, "pid": pid}
            adapters = model_root / "adapters"
            target = adapters / "personal" / pid
            arguments = development.train_arguments(job, bundle, adapters)
            log = campaign / "logs" / model_root.name / "training" / f"{pid}.log"
            began = time.monotonic()
            if (target / "training_result.json").exists():
                development.completed_config(target, bundle, job, arguments, environment)
                print(f"SKIP validated {model['model']} participant={pid}", flush=True)
            else:
                if time.monotonic() - started >= max_hours * 3600:
                    return finish("budget_limit")
                if target.exists() and any(target.iterdir()):
                    if not resume:
                        raise RuntimeError(f"Partial target {target}; inspect and explicitly resume a complete checkpoint")
                    arguments += ["--resume-from-checkpoint", str(development.resume_checkpoint(target))]
                log.parent.mkdir(parents=True, exist_ok=True)
                status("running", stage="training", current_job=job, current_log=str(log))
                print(f"TRAIN {len(progress)+1}/{expected} {model['model']} participant={pid} log={log}", flush=True)
                with log.open("a", buffering=1) as stream:
                    subprocess.run([sys.executable, "-u", "-m", "src.lora_train", *arguments], cwd=lora_train.ROOT,
                                   env=child_env, stdout=stream, stderr=subprocess.STDOUT, check=True)
                development.completed_config(target, bundle, job, development.train_arguments(job, bundle, adapters), environment)
            result = json.loads((target / "training_result.json").read_text())
            if not math.isfinite(float(result["validation_metrics"]["eval_loss"])):
                raise ValueError(f"Non-finite support validation loss at {target}")
            progress.append({**job, "status": "complete", "result": str(target / "training_result.json"),
                             "train_runtime_seconds": result["train_metrics"]["train_runtime"],
                             "wall_seconds_this_invocation": time.monotonic() - began})
            write_json(campaign / "final_progress.json", progress)
            print(f"DONE {len(progress)}/{expected}", flush=True)
        remaining = max_hours * 3600 - (time.monotonic() - started)
        if remaining <= 0:
            return finish("budget_limit")
        evaluation = model_root / "evaluation"
        arguments = evaluation_arguments(model, prepared, model_root, remaining)
        if evaluation.exists() and any(evaluation.iterdir()):
            arguments.append("--resume")
        log = campaign / "logs" / model_root.name / "evaluation.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        status("running", stage="evaluation", current_model=model["model"], current_log=str(log))
        print(f"EVALUATE {model['model']} conditions={CONDITIONS} log={log}", flush=True)
        with log.open("a", buffering=1) as stream:
            subprocess.run([sys.executable, "-u", "-m", "src.lora_eval", *arguments], cwd=lora_train.ROOT,
                           env=child_env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        eval_status = json.loads((evaluation / "evaluation_status.json").read_text())
        if eval_status.get("status") == "budget_limit":
            return finish("budget_limit")
        if eval_status.get("status") != "complete":
            raise ValueError(f"Evaluation did not finish or stop at its budget: {evaluation}")
        report = json.loads((evaluation / "comparison.json").read_text())
        contrasts = report.get("paired_contrasts", [])
        if (report.get("mock") is not False or report.get("n") != len(pids)
                or set(report.get("conditions", {})) != set(CONDITIONS)
                or len(contrasts) != 2
                or {(row.get("left"), row.get("right")) for row in contrasts} != {("personal", "empty"), ("personal", "shuffled")}
                or any(row.get("n") != len(pids) for row in contrasts)):
            raise ValueError("Final evaluation report has wrong backend, cohort size or conditions")
        reports[model["model"]] = {"comparison": str(evaluation / "comparison.json"),
                                    "comparison_sha256": lora_data.hash_file(evaluation / "comparison.json"),
                                    "report": report}
        write_json(campaign / "evaluation_progress.json", reports)
    return finish("complete")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drive-root", type=Path, required=True)
    ap.add_argument("--study", default=STUDY)
    ap.add_argument("--cohort", type=Path, required=True)
    ap.add_argument("--development-protocol", type=Path, required=True)
    ap.add_argument("--max-wall-hours", type=float, default=10)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    if (not args.study or args.study != Path(args.study).name or args.study in (".", "..")
            or not math.isfinite(args.max_wall_hours) or args.max_wall_hours <= 0):
        ap.error("Invalid campaign name or wall budget")
    campaign = args.drive_root / args.study
    import fcntl
    with lock_path(campaign).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This final campaign already has an active runner; no duplicate launched")
        try:
            return run_campaign(args.drive_root, campaign, args.cohort, args.development_protocol,
                                args.max_wall_hours, args.resume, args.prepare_only)
        except Exception as error:
            previous_path = campaign / "runner_status.json"
            previous = json.loads(previous_path.read_text()) if previous_path.is_file() else {}
            write_json(previous_path, {**previous, "status": "failed", "pid": os.getpid(),
                       "error": f"{type(error).__name__}: {error}", "updated_at": utcnow(),
                       "note": "Completed adapters and raw generations preserved; inspect before resuming"})
            raise


if __name__ == "__main__":
    main()

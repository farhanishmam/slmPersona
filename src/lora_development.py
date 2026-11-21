"""Run a frozen, personal-LoRA development confirmation with durable progress.

This stage selects additional development people without using their outcomes.
It never generates or scores the benchmark. Run it as a detached process so a
notebook connection loss does not hide the authoritative progress files.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from src import lora_data, lora_train

STUDY = "lora-development-confirmation-001"
INDEPENDENT_STUDY = "lora-development-independent-001"
PAPER_COHORT_PATH = Path("/content/drive/MyDrive/twin2k-vector-qualification/artifacts/layer_selection/shared/layer_selection_cohort_n200_seed42.json")
PAPER_COHORT_FILE_SHA256 = "eb5ad48121dc86d321083f0f04472287acbc1baef857732fcb9b311971ae2631"
PAPER_COHORT_PAYLOAD_SHA256 = "6293536eef473faedf6155f42b002b55002626f63b8d119bd4c4ff552bf3bf86"
TRIALS = [
    {"name": "pilot-candidate", "epochs": 3, "learning_rate": 2e-4},
    {"name": "longer-training", "epochs": 5, "learning_rate": 2e-4},
    {"name": "higher-learning-rate", "epochs": 3, "learning_rate": 4e-4},
]
MODEL_CAMPAIGNS = [
    ("Qwen/Qwen3-0.6B", "lora-smoke-001"),
    ("Qwen/Qwen3-1.7B", "lora-smoke-17b-001"),
    ("Qwen/Qwen3-4B", "lora-smoke-4b-001"),
    ("Qwen/Qwen3-8B", "lora-smoke-8b-001"),
]


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def freeze_json(path: Path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Frozen record changed: {path}. Use a fresh study.")
    else:
        write_json(path, value)


def select_cohort(manifest: dict, count: int = 20, study: str = STUDY,
                  paper_cohort: Path = PAPER_COHORT_PATH, prior_shared_validation_pids=None):
    """Select from the paper's exact frozen development cohort, without fallback."""
    paper_cohort = Path(paper_cohort)
    if not paper_cohort.is_file():
        raise FileNotFoundError(
            f"Missing original paper development cohort: {paper_cohort}. "
            "Supply the original layer_selection_cohort_n200_seed42.json with --paper-cohort; "
            "a new seed-42 sample cannot replace it.")
    raw = paper_cohort.read_bytes()
    file_hash = hashlib.sha256(raw).hexdigest()
    if file_hash != PAPER_COHORT_FILE_SHA256:
        raise ValueError("Original paper development cohort file SHA-256 mismatch")
    document = json.loads(raw)
    if not isinstance(document, dict):
        raise ValueError("Original paper cohort must be a JSON object")
    payload_hash = hashlib.sha256(json.dumps(
        {k: v for k, v in document.items() if k != "payload_sha256_without_hash_field"},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    stored_hash = document.get("payload_sha256_without_hash_field")
    if stored_hash is not None and (stored_hash != payload_hash or stored_hash != PAPER_COHORT_PAYLOAD_SHA256):
        raise ValueError("Original paper development cohort internal payload SHA-256 mismatch")
    if document.get("seed") != 42:
        raise ValueError("Original paper development cohort seed must be 42")
    if (document.get("dataset_revision") != lora_data.DATASET_REVISION
            or manifest.get("dataset_revision") != lora_data.DATASET_REVISION):
        raise ValueError("Original paper cohort and LoRA manifest must use the pinned dataset revision")
    raw_pids = document.get("pids")
    if not isinstance(raw_pids, list):
        raise ValueError("Original paper development cohort must contain a list of 200 unique PIDs")
    paper_pids = [str(p) for p in raw_pids]
    if len(paper_pids) != 200 or len(set(paper_pids)) != 200:
        raise ValueError("Original paper development cohort must contain exactly 200 unique PIDs")
    original_pids = [str(p) for split in ("train", "validation", "test") for p in manifest["splits"][split]]
    known = set(original_pids)
    if len(original_pids) != 2058 or len(known) != 2058:
        raise ValueError("Original LoRA splits must partition exactly 2,058 unique participants")
    if not set(paper_pids) <= known:
        raise ValueError("Original paper development cohort contains unknown participant IDs")
    prior = sorted(map(str, manifest["evaluation_pids"]))
    if len(prior) != 4 or len(set(prior)) != 4 or not set(prior) <= known:
        raise ValueError("Original personal pilot must identify four unique known participants")
    shared_validation = sorted(set(map(str, prior_shared_validation_pids or [])))
    if not set(shared_validation) <= known:
        raise ValueError("Previous shared-pilot validation contains unknown participant IDs")
    prior_tuning = set(prior) | set(shared_validation)
    paper_holdout = sorted(known - set(paper_pids))
    prior_in_holdout = sorted(set(prior) & set(paper_holdout))
    prior_tuning_in_holdout = sorted(prior_tuning & set(paper_holdout))
    pool = sorted(set(paper_pids) - prior_tuning)
    if count < 1 or len(pool) < count:
        raise ValueError("Insufficient independent development participants")
    ranked = sorted(pool, key=lambda p: (hashlib.sha256(f"{study}:{p}".encode()).hexdigest(), p))
    selected = sorted(ranked[:count])
    return {
        "stage": "personal_lora_development_confirmation",
        "selection": "First N ascending SHA256(study + ':' + pid) from the exact paper development cohort excluding previous personal-pilot and shared-pilot validation participants; no outcome-based selection",
        "selection_namespace": study, "new_development_pids": selected,
        "paper_cohort_source": str(paper_cohort.resolve()),
        "paper_cohort_file_sha256": file_hash,
        "paper_cohort_payload_sha256": payload_hash,
        "paper_development_pids": paper_pids,
        "paper_holdout_pids": paper_holdout,
        "previous_pilot_development_pids": prior,
        "previous_shared_pilot_validation_pids": shared_validation,
        "previous_tuning_pids": sorted(prior_tuning),
        "previous_pilot_in_paper_development_pids": sorted(set(prior) & set(paper_pids)),
        "previous_pilot_in_paper_holdout_pids": prior_in_holdout,
        "previous_tuning_in_paper_holdout_pids": prior_tuning_in_holdout,
        "exclude_from_final_lora_evaluation": sorted(set(paper_pids) | prior_tuning),
        "conservative_final_eligible_pids": sorted(set(paper_holdout) - prior_tuning),
        "counts": {"paper_development": len(paper_pids), "paper_holdout": len(paper_holdout),
                   "previous_personal_pilot_in_paper_holdout": len(prior_in_holdout),
                   "previous_shared_pilot_validation": len(shared_validation),
                   "previous_tuning_in_paper_holdout": len(prior_tuning_in_holdout),
                   "provisional_final_eligible": len(paper_holdout) - len(prior_tuning_in_holdout)},
        "original_validation_pids_sha256": lora_train.canonical_hash(sorted(manifest["splits"]["validation"])),
        "original_test_split_unchanged": True,
        "paper_development_split_alignment": "exact original file verified; all new development participants are members",
        "final_cohort_status": "not frozen; reconcile all prior development exclusions, including shared-pilot validation participants, before final evaluation",
    }


def select_independent_cohort(manifest: dict, count: int = 20, study: str = INDEPENDENT_STUDY,
                              prior_shared_validation_pids=None):
    """Freeze a separate LoRA development subset without claiming paper alignment."""
    if manifest.get("dataset_revision") != lora_data.DATASET_REVISION:
        raise ValueError("Independent LoRA cohort requires the pinned dataset revision")
    splits = {name: list(map(str, manifest["splits"][name])) for name in ("train", "validation", "test")}
    all_pids = [pid for pids in splits.values() for pid in pids]
    known = set(all_pids)
    if len(all_pids) != 2058 or len(known) != 2058:
        raise ValueError("Original LoRA splits must partition exactly 2,058 unique participants")
    prior = sorted(map(str, manifest["evaluation_pids"]))
    if len(prior) != 4 or len(set(prior)) != 4 or not set(prior) <= known:
        raise ValueError("Original personal pilot must identify four unique known participants")
    shared_validation = sorted(set(map(str, prior_shared_validation_pids or [])))
    if not set(shared_validation) <= set(splits["validation"]):
        raise ValueError("Previous shared-pilot validation participants must belong to the original validation split")
    prior_tuning = set(prior) | set(shared_validation)
    pool = sorted(set(splits["validation"]) - prior_tuning)
    if count < 1 or count > len(pool):
        raise ValueError("Insufficient independent development participants")
    ranked = sorted(pool, key=lambda p: (hashlib.sha256(f"{study}:{p}".encode()).hexdigest(), p))
    selected = sorted(ranked[:count])
    excluded = sorted(prior_tuning | set(selected))
    return {
        "stage": "personal_lora_development_confirmation",
        "cohort_source": "independent_lora",
        "selection": "First N ascending SHA256(study + ':' + pid) from original LoRA validation participants excluding all previous personal-pilot and shared-validation participants; no outcome-based selection",
        "selection_namespace": study,
        "eligible_development_pool_sha256": lora_train.canonical_hash(pool),
        "eligible_development_pool_size": len(pool),
        "new_development_pids": selected,
        "previous_pilot_development_pids": prior,
        "previous_shared_pilot_validation_pids": shared_validation,
        "previous_tuning_pids": sorted(prior_tuning),
        "exclude_from_final_lora_evaluation": excluded,
        "original_validation_pids_sha256": lora_train.canonical_hash(sorted(splits["validation"])),
        "original_test_split_unchanged": True,
        "original_test_pids_after_tuning_exclusions": sorted(set(splits["test"]) - set(excluded)),
        "paper_development_split_alignment": "Separate LoRA cohort; no claim of membership in the paper's original 200-person development cohort",
        "final_cohort_status": "not frozen; select final evaluation participants independently of outcomes and exclude every recorded tuning participant",
    }


def job_grid(models, pids, trials=TRIALS):
    # Confirm the original candidate on every model before exploring neighbors.
    for trial in trials:
        for model in models:
            for pid in pids:
                yield {"model": model["model"], "revision": model["revision"],
                       "smoke_campaign": model["smoke_campaign"], "pid": pid, **trial}


def job_key(row):
    return (row["model"], row["name"], row["pid"])


def summarize(results, models, pids, trials=TRIALS, status="complete"):
    expected = {job_key(j) for j in job_grid(models, pids, trials)}
    seen = [job_key(r) for r in results]
    if len(seen) != len(set(seen)) or not set(seen) <= expected:
        raise ValueError("Duplicate or unexpected development result")
    if status == "complete" and set(seen) != expected:
        raise ValueError("Cannot mark an incomplete development grid complete")
    candidates, recommendations = [], []
    for model in models:
        eligible = []
        for trial in trials:
            rows = [r for r in results if r["model"] == model["model"] and r["name"] == trial["name"]]
            if {r["pid"] for r in rows} == set(pids):
                losses = [float(r["validation_loss"]) for r in rows]
                if not all(math.isfinite(x) for x in losses):
                    raise ValueError("Non-finite development loss")
                candidate = {"model": model["model"], **trial, "participants": len(rows),
                             "mean_validation_loss": sum(losses) / len(losses)}
                eligible.append(candidate)
                candidates.append(candidate)
        if len(eligible) == len(trials):
            recommendations.append(min(eligible, key=lambda r: (r["mean_validation_loss"], r["epochs"], r["learning_rate"])))
    return {"status": status, "completed_targets": len(results), "expected_targets": len(expected),
            "candidates": candidates, "development_recommendations": recommendations,
            "final_test_evaluated": False, "updated_at": utcnow()}


def prepare_campaign(base: Path, campaign: Path, count: int, paper_cohort: Path = PAPER_COHORT_PATH,
                     cohort_source: str = "paper"):
    old_bundle = base / "lora-smoke-001/bundle"
    old = lora_data.load_manifest(old_bundle)
    pilot = json.loads((base / "lora-validation-pilot-001/validation_summary.json").read_text())
    if pilot.get("status") != "complete" or pilot.get("completed_targets") != 80 or pilot.get("final_test_evaluated") is not False:
        raise ValueError("The preceding validation pilot must be complete with no final test evaluation")
    shared_validation_pids = [row["pid"] for row in lora_data.read_jsonl(old_bundle / "shared/validation.jsonl")]
    if cohort_source == "paper":
        cohort = select_cohort(old, count, campaign.name, paper_cohort,
                               prior_shared_validation_pids=shared_validation_pids)
    elif cohort_source == "independent_lora":
        if campaign.name == STUDY:
            raise ValueError("Independent LoRA selection requires a separate study name")
        cohort = select_independent_cohort(old, count, campaign.name,
                                           prior_shared_validation_pids=shared_validation_pids)
    else:
        raise ValueError("Unknown cohort source")
    freeze_json(campaign / "cohort.json", cohort)
    freeze_json(campaign / "personal_pids.json", cohort["new_development_pids"])
    models = []
    for model, smoke in MODEL_CAMPAIGNS:
        record = json.loads((base / smoke / "model.json").read_text())
        if record["model"] != model:
            raise ValueError("Frozen model identity mismatch")
        models.append({"model": model, "revision": record["revision"], "smoke_campaign": smoke})

    raw = base / "lora-smoke-001/data/raw"
    wave_dir = raw / "wave_split/chunks"
    files = sorted(wave_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"Missing original pinned dataset: {wave_dir}")
    source_hashes = {str(p.resolve()): lora_data.hash_file(p) for p in files}
    if lora_data.verify_snapshot(wave_dir, source_hashes) != "snapshot_file_hashes":
        raise ValueError("Pinned dataset content hashes are required")
    if source_hashes != old["source_sha256"]:
        raise ValueError("Dataset differs from the original pilot source")

    bundle = campaign / "bundle"
    if not bundle.exists():
        import pyarrow.parquet as pq
        columns = ["pid", "wave1_3_persona_json", "wave4_Q_wave1_3_A", "wave4_Q_wave4_A"]
        rows = [r for p in files for r in pq.read_table(p, columns=columns).to_pylist()]
        lora_data.prepare(rows, bundle, seed=42, personal_pids=cohort["new_development_pids"],
                          cohort_role="development", max_shared_train_examples=512,
                          max_shared_validation_examples=64, source_hashes=source_hashes,
                          source_revision_verified=True, source_revision_evidence="snapshot_file_hashes")
    manifest = lora_data.load_manifest(bundle)
    if (manifest.get("cohort_role") != "development" or manifest["splits"] != old["splits"]
            or manifest["evaluation_pids"] != cohort["new_development_pids"]
            or manifest["source_sha256"] != source_hashes
            or not manifest.get("source_revision_verified")
            or (bundle / "eval").exists()):
        raise ValueError("Development bundle identity, role or leakage boundary mismatch")
    for pid in cohort["new_development_pids"]:
        train, val = [lora_data.read_jsonl(bundle / "personal" / pid / f"{s}.jsonl") for s in ("train", "validation")]
        lora_train.validate_rows(train, val, manifest, "personal", pid)
    env = lora_train.environment()
    if not env["gpu"] or any("A100" not in g["name"] for g in env["gpu"]):
        raise RuntimeError("This campaign requires the matched A100 environment")
    source = json.loads((lora_train.ROOT / "SOURCE_MANIFEST.json").read_text())
    protocol = {"stage": "personal_lora_development_confirmation", "models": models,
                "cohort": cohort, "trials": TRIALS, "seed": 42, "rank": 8, "alpha": 16,
                "dropout": .05, "batch_size": 1, "gradient_accumulation": 8,
                "max_length": 8192, "save_steps": 25, "max_skip_fraction": 0,
                "source_id": source["source_id"], "environment": env,
                "bundle_sha256": lora_data.hash_file(bundle / "manifest.json"),
                "pilot_summary_sha256": lora_data.hash_file(base / "lora-validation-pilot-001/validation_summary.json"),
                "selection": "Minimum equal-participant mean held-out support-answer token loss; separate settings per model; only after all candidates complete",
                "tie_break": "Fewer epochs, then lower learning rate",
                "schedule": "trial, then model size, then lexicographic participant ID",
                "benchmark_test_evaluation_enabled": False,
                "scope": "Personal LoRA only; shared adapters are not trained in this stage",
                "limitations": "20 additional development people, one seed, three prespecified configurations; not a proof of global optimality or identity recovery"}
    freeze_json(campaign / "development_protocol.json", protocol)
    preflight_tokenization(base, campaign, bundle, models, cohort["new_development_pids"])
    return bundle, models, cohort["new_development_pids"], env


def preflight_tokenization(base, campaign, bundle, models, pids):
    """Check every selected person's examples before starting any GPU fit."""
    from transformers import AutoTokenizer

    reports = []
    for model in models:
        tokenizer = AutoTokenizer.from_pretrained(
            model["model"], revision=model["revision"], trust_remote_code=False,
            cache_dir=str(base / model["smoke_campaign"] / "hf-cache/hub"),
        )
        for pid in pids:
            for split in ("train", "validation"):
                rows = list(lora_data.read_jsonl(bundle / "personal" / pid / f"{split}.jsonl"))
                encoded, report = lora_train.encode_rows(rows, tokenizer, 8192, 0)
                reports.append({"model": model["model"], "revision": model["revision"],
                                "pid": pid, "split": split, **report,
                                "longest_example_tokens": max(len(r["input_ids"]) for r in encoded)})
        print(f"Tokenization preflight passed: {model['model']} ({len(pids)} people)", flush=True)
    freeze_json(campaign / "tokenization_preflight.json", reports)


def train_arguments(job, bundle, output):
    return ["--mode", "personal", "--bundle", str(bundle), "--output", str(output),
            "--pid", job["pid"], "--model", job["model"], "--revision", job["revision"],
            "--epochs", str(job["epochs"]), "--learning-rate", str(job["learning_rate"]),
            "--max-steps", "-1", "--seed", "42", "--rank", "8", "--alpha", "16",
            "--dropout", "0.05", "--batch-size", "1", "--gradient-accumulation", "8",
            "--max-length", "8192", "--save-steps", "25", "--max-skip-fraction", "0"]


def completed_config(target, bundle, job, arguments, env):
    config = lora_train.validate_adapter(target / "adapter", bundle, job["model"], job["revision"],
                                         mode="personal", pid=job["pid"])
    parsed = lora_train.parser().parse_args(arguments)
    if config["hyperparameters"] != lora_train.hyperparameters(parsed) or config["environment"] != env:
        raise ValueError(f"Completed target differs from frozen settings/environment: {target}")


def resume_checkpoint(target: Path):
    required = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "adapter_config.json", "adapter_model.safetensors")
    candidates = [p for p in (target / "checkpoints").glob("checkpoint-*")
                  if p.name.removeprefix("checkpoint-").isdigit()
                  and all((p / n).is_file() for n in required) and any(p.glob("rng_state*.pth"))]
    if not candidates:
        raise RuntimeError(f"No complete checkpoint at {target}; preserve this partial target and investigate before continuing")
    return max(candidates, key=lambda p: int(p.name.split("-")[-1]))


def run_campaign(base: Path, campaign: Path, count: int, max_hours: float, resume: bool, prepare_only: bool,
                 paper_cohort: Path = PAPER_COHORT_PATH, cohort_source: str = "paper"):
    bundle, models, pids, env = prepare_campaign(base, campaign, count, paper_cohort, cohort_source)
    print(f"Prepared frozen development cohort: {len(pids)} new people; {len(models)} models; {len(TRIALS)} settings", flush=True)
    if prepare_only:
        return
    started = time.monotonic()
    results = []
    jobs = list(job_grid(models, pids))
    write_json(campaign / "runner_status.json", {"status": "running", "pid": os.getpid(), "started_at": utcnow(),
                                                "expected_targets": len(jobs), "max_wall_hours_this_invocation": max_hours})
    for index, job in enumerate(jobs):
        output = campaign / job["model"].split("/")[-1] / job["name"] / "adapters"
        target = output / "personal" / job["pid"]
        arguments = train_arguments(job, bundle, output)
        log = campaign / "logs" / job["model"].split("/")[-1] / job["name"] / f"{job['pid']}.log"
        began = time.monotonic()
        if (target / "training_result.json").exists():
            completed_config(target, bundle, job, arguments, env)
            print(f"SKIP validated {index + 1}/{len(jobs)} {job['model']} {job['name']} {job['pid']}", flush=True)
        else:
            if time.monotonic() - started >= max_hours * 3600:
                summary = summarize(results, models, pids, status="budget_limit")
                write_json(campaign / "development_summary.json", summary)
                write_json(campaign / "runner_status.json", {**summary, "pid": os.getpid()})
                print(json.dumps(summary), flush=True)
                return
            if target.exists() and any(target.iterdir()):
                if not resume:
                    raise RuntimeError(f"Partial target: {target}. Inspect then explicitly use --resume; completed targets are safe to skip")
                arguments.extend(["--resume-from-checkpoint", str(resume_checkpoint(target))])
            log.parent.mkdir(parents=True, exist_ok=True)
            write_json(campaign / "runner_status.json", {"status": "running", "pid": os.getpid(),
                        "completed_targets": len(results), "expected_targets": len(jobs), "current_job": job,
                        "current_log": str(log), "updated_at": utcnow()})
            print(f"TRAIN {index + 1}/{len(jobs)} {job['model']} {job['name']} pid={job['pid']} log={log}", flush=True)
            child_env = dict(os.environ, HF_HOME=str(base / job["smoke_campaign"] / "hf-cache"), TOKENIZERS_PARALLELISM="false")
            with log.open("a", buffering=1) as stream:
                subprocess.run([sys.executable, "-u", "-m", "src.lora_train", *arguments], cwd=lora_train.ROOT,
                               env=child_env, stdout=stream, stderr=subprocess.STDOUT, check=True)
            completed_config(target, bundle, job, train_arguments(job, bundle, output), env)
        result = json.loads((target / "training_result.json").read_text())
        loss = float(result["validation_metrics"]["eval_loss"])
        if not math.isfinite(loss):
            raise ValueError(f"Non-finite loss at {target}")
        results.append({**job, "validation_loss": loss, "result": str(target / "training_result.json"),
                        "train_runtime_seconds": result["train_metrics"]["train_runtime"],
                        "wall_seconds_this_invocation": time.monotonic() - began})
        write_json(campaign / "development_progress.json", results)
        print(f"DONE {len(results)}/{len(jobs)} loss={loss:.6f}", flush=True)
    summary = summarize(results, models, pids)
    write_json(campaign / "development_summary.json", summary)
    write_json(campaign / "runner_status.json", {**summary, "pid": os.getpid()})
    print(json.dumps(summary), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drive-root", type=Path, required=True)
    ap.add_argument("--study", default=STUDY)
    ap.add_argument("--participants", type=int, default=20)
    ap.add_argument("--cohort-source", choices=("paper", "independent_lora"), default="paper",
                    help="Explicitly select the paper cohort or a separately documented LoRA cohort")
    ap.add_argument("--paper-cohort", type=Path, default=PAPER_COHORT_PATH,
                    help="Original frozen paper N=200 cohort JSON; its exact SHA-256 is required")
    ap.add_argument("--max-wall-hours", type=float, default=10)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if (not args.study or args.study != Path(args.study).name or args.study in (".", "..")
            or not math.isfinite(args.max_wall_hours) or args.max_wall_hours <= 0):
        ap.error("Invalid study name or time limit")
    if args.cohort_source == "independent_lora" and args.study == STUDY:
        ap.error("Independent LoRA selection requires a separate --study name")
    campaign = args.drive_root / args.study
    import fcntl
    lock_path = Path(tempfile.gettempdir()) / ("lora-development-" + hashlib.sha256(str(campaign.resolve()).encode()).hexdigest() + ".lock")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This development campaign already has an active runner; no duplicate launched")
        try:
            run_campaign(args.drive_root, campaign, args.participants, args.max_wall_hours, args.resume,
                         args.prepare_only, args.paper_cohort, args.cohort_source)
        except Exception as error:
            write_json(campaign / "runner_status.json", {"status": "failed", "pid": os.getpid(),
                       "error": f"{type(error).__name__}: {error}", "updated_at": utcnow(),
                       "note": "Completed adapters and logs preserved; inspect before resuming"})
            raise


if __name__ == "__main__":
    main()

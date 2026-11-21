"""Audited, GPU-only continuation of the registered final LoRA campaign.

The frozen source and original protocols are never rewritten. New fits invoke
the original training CLI, which records the real 80GB hardware. A separate
manifest binds the 755 old fits, 45 remaining IDs, and the evaluation overlay.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

STUDY = "lora-final-paper-holdout-n200-001"
SOURCE_ID = "79ed913f80aa601b1e7db996679bfa2f08b28a1a92df6ef3b04bb356e9b8ced9"
ARCHIVE_SHA = "98d5759cdd71e263b45785c5fe9d752fff56304217676bb49789edfc0f9142e9"
MIGRATION_NAME = "a100-40gb-to-80gb-20261114"
SCRIPT_NAMES = ("lora_a10080_resume.py", "lora_a10080_eval.py", "lora_a10080_verify.py")
MODEL = "Qwen/Qwen3-8B"


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def freeze(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Immutable migration record changed: {path}")
    else:
        write(path, value)


def require_transition(old, current):
    old_gpu = [{"name": "NVIDIA A100-SXM4-40GB", "memory_mib": 40960, "driver": "580.82.07"}]
    new_gpu = [{"name": "NVIDIA A100-SXM4-80GB", "memory_mib": 81920, "driver": "580.82.07"}]
    if old.get("gpu") != old_gpu or current.get("gpu") != new_gpu:
        raise ValueError("Only the registered A100 40GB to 80GB transition is permitted")
    if {k: v for k, v in old.items() if k != "gpu"} != {k: v for k, v in current.items() if k != "gpu"}:
        raise ValueError("Python, packages or source differs; this is not a GPU-only transition")


def verify_source(repo, campaign):
    if campaign.name != STUDY or sha(campaign / "source.zip") != ARCHIVE_SHA:
        raise ValueError("Wrong campaign or frozen source archive")
    manifest = read(repo / "SOURCE_MANIFEST.json")
    identity = hashlib.sha256(json.dumps(manifest["files"], sort_keys=True).encode()).hexdigest()
    if identity != SOURCE_ID or manifest["source_id"] != SOURCE_ID:
        raise ValueError("Frozen source identity differs")
    for name, digest in manifest["files"].items():
        path = repo / name
        if path.is_symlink() or not path.is_file() or sha(path) != digest:
            raise ValueError(f"Frozen source changed: {name}")
    expected_lora = {name for name in manifest["files"] if name.startswith("src/lora_") and name.endswith(".py")}
    if {str(p.relative_to(repo)) for p in (repo / "src").glob("lora_*.py")} != expected_lora:
        raise ValueError("Unexpected LoRA source files affect provenance")
    return manifest


def prepare_unchanged(final, campaign, original, current):
    """Run original preparation, permitting only the documented GPU difference.

    Intercept the final-protocol freeze at one exact path, compare every other
    field, and preserve its original bytes. All other original guards execute.
    """
    original_freeze = final.freeze_json
    protocol_path = campaign / "final_protocol.json"
    digest_before = sha(protocol_path)

    def preserve_protocol(path, value):
        if Path(path).resolve() == protocol_path.resolve():
            candidate = copy.deepcopy(value)
            if candidate.get("environment") != current:
                raise ValueError("Preparation did not record the actual current environment")
            candidate["environment"] = original["environment"]
            if candidate != original:
                raise ValueError("Final protocol differs beyond the approved hardware change")
            return
        return original_freeze(path, value)

    final.freeze_json = preserve_protocol
    try:
        prepared = final.prepare_campaign(campaign.parent, campaign, campaign / "inputs/cohort.json",
                                          campaign / "inputs/development_protocol.json")
    finally:
        final.freeze_json = original_freeze
    if sha(protocol_path) != digest_before:
        raise ValueError("Original protocol was modified")
    return prepared


def validate_fit(final, campaign, prepared, job, expected_environment):
    target = campaign / job["model"].split("/")[-1] / "adapters/personal" / job["pid"]
    args = final.development.train_arguments(job, prepared["bundle"], target.parents[1])
    final.development.completed_config(target, prepared["bundle"], job, args, expected_environment)
    config, result = read(target / "training_config.json"), read(target / "training_result.json")
    for split, key in (("train", "training_data_sha256"), ("validation", "validation_data_sha256")):
        if config.get(key) != sha(prepared["bundle"] / "personal" / job["pid"] / f"{split}.jsonl"):
            raise ValueError(f"Support data differs for {target}")
    if not math.isfinite(float(result["validation_metrics"]["eval_loss"])):
        raise ValueError(f"Nonfinite validation loss: {target}")
    record = {"config_sha256": sha(target / "training_config.json"),
              "result_sha256": sha(target / "training_result.json"),
              "adapter_sha256": result["adapter_sha256"]}
    progress = {**job, "status": "complete", "result": str(target / "training_result.json"),
                "train_runtime_seconds": result["train_metrics"]["train_runtime"],
                "wall_seconds_this_invocation": 0}
    return str(target.relative_to(campaign)), record, progress


def audit(final, campaign, prepared, migration_dir, current):
    from lora_a10080_verify import verify_completed_evaluation
    manifest_path = migration_dir / "migration.json"
    existing = read(manifest_path) if manifest_path.exists() else None
    original = read(campaign / "final_protocol.json")
    require_transition(original["environment"], current)
    scripts = {name: sha(Path(__file__).parent / name) for name in SCRIPT_NAMES}
    bindings = {str(path.relative_to(campaign)): sha(path) for path in (
        campaign / "final_protocol.json", campaign / "notebook_config.json", campaign / "source.zip",
        campaign / "bundle/manifest.json", campaign / "cohort.json", campaign / "personal_pids.json")}
    if existing:
        if (existing["script_sha256"] != scripts or existing["original_files_sha256"] != bindings
                or existing["to_environment"] != current or existing["from_environment"] != original["environment"]
                or existing["campaign_dir"] != str(campaign) or existing["study"] != STUDY):
            raise ValueError("Migration source, protocol, location or hardware changed")
    baseline, pending, progress, recovered_receipts = {}, [], [], []
    for model in prepared["models"]:
        for pid in prepared["pids"]:
            job = {**model, "pid": pid}
            relative = f"{model['model'].split('/')[-1]}/adapters/personal/{pid}"
            target = campaign / relative
            legacy = existing is None or relative in existing["baseline_fits"]
            if (target / "training_result.json").is_file():
                if not legacy and (model["model"] != MODEL or pid not in existing["new_target_pids"]):
                    raise ValueError("Unregistered new fit")
                rel, record, row = validate_fit(final, campaign, prepared, job,
                                               original["environment"] if legacy else current)
                if legacy:
                    if existing and existing["baseline_fits"].get(rel) != record:
                        raise ValueError(f"Original fit changed: {rel}")
                    baseline[rel] = record
                else:
                    receipt_path = migration_dir / "new_fits" / f"{pid}.json"
                    receipt = {"target": rel, "hardware_migration_sha256": sha(manifest_path), **record}
                    if receipt_path.exists() and read(receipt_path) != receipt:
                        raise ValueError(f"Previously recorded 80GB fit changed: {rel}")
                    if not receipt_path.exists():
                        # A process may stop after publishing its validated adapter
                        # but before recording this external provenance receipt.
                        recovered_receipts.append((receipt_path, receipt))
                progress.append(row)
                if len(progress) % 20 == 0:
                    print(f"AUDIT validated {len(progress)} completed fits", flush=True)
            else:
                if model["model"] != MODEL or (existing and (legacy or pid not in existing["new_target_pids"])):
                    raise ValueError(f"Unexpected missing original fit: {relative}")
                if (migration_dir / "new_fits" / f"{pid}.json").exists():
                    raise ValueError(f"Previously recorded 80GB fit is now incomplete: {relative}")
                if target.exists() and any(target.iterdir()):
                    partial_config = read(target / "training_config.json")
                    if not existing or partial_config.get("environment") != current:
                        raise ValueError(f"Unapproved partial target; preserved for inspection: {relative}")
                    parsed = final.lora_train.parser().parse_args(final.development.train_arguments(job, prepared["bundle"], target.parents[1]))
                    expected_partial = {"schema_version": 1, "mode": "personal", "pid": pid,
                                        "model": model["model"], "model_revision": model["revision"],
                                        "manifest_sha256": sha(prepared["bundle"] / "manifest.json"),
                                        "training_data_sha256": sha(prepared["bundle"] / "personal" / pid / "train.jsonl"),
                                        "validation_data_sha256": sha(prepared["bundle"] / "personal" / pid / "validation.jsonl"),
                                        "hyperparameters": final.lora_train.hyperparameters(parsed)}
                    if any(partial_config.get(key) != value for key, value in expected_partial.items()):
                        raise ValueError(f"Partial 80GB target configuration changed: {relative}")
                    final.development.resume_checkpoint(target)  # Validate full 80GB checkpoint; never migrate a partial40GB fit.
                pending.append(pid)
    if len(baseline) != 755 or sum(k.startswith("Qwen3-8B/") for k in baseline) != 155:
        raise ValueError("Migration must preserve exactly755 old fits, including155 8B fits")
    new_pids = [pid for pid in prepared["pids"] if f"Qwen3-8B/adapters/personal/{pid}" not in baseline]
    if len(new_pids) != 45 or (existing and (existing["baseline_fits"] != baseline or existing["new_target_pids"] != new_pids)):
        raise ValueError("Registered remaining45 participants changed")
    original_reports = read(campaign / "evaluation_progress.json")
    evaluations = {}
    for model in prepared["models"][:-1]:
        print("AUDIT validating completed evaluation:", model["model"], flush=True)
        result = verify_completed_evaluation(campaign / model["model"].split("/")[-1] / "evaluation",
                    prepared["bundle"], model, prepared["pids"], original["environment"],
                    wave_dir=prepared["wave_dir"], mapping=prepared["mapping"],
                    expected_report=original_reports[model["model"]])
        evaluations[model["model"]] = result
    if existing and evaluations != existing["completed_evaluations"]:
        raise ValueError("Previously completed model evaluation bytes changed")
    if not existing:
        old_status = read(campaign / "runner_status.json")
        if old_status.get("status") != "budget_limit" or old_status.get("completed_targets") != 755:
            raise ValueError("Original run is not at its audited755-fit budget boundary")
        eval_dir = campaign / "Qwen3-8B/evaluation"
        if eval_dir.exists() and any(eval_dir.iterdir()):
            raise ValueError("Unexpected existing8B evaluation; do not mix inference hardware")
        for name in ("runner_status.json", "runner_launch.json", "final_summary.json", "final_progress.json", "evaluation_progress.json"):
            freeze(migration_dir / "before" / name, read(campaign / name))
        existing = {"schema_version": 1, "study": STUDY, "campaign_dir": str(campaign),
                    "created_at": now(), "reason": "User authorized continuation on available A10080GB; original40GB unavailable",
                    "source_id": SOURCE_ID, "source_archive_sha256": ARCHIVE_SHA,
                    "model_revision": prepared["models"][-1]["revision"],
                    "original_files_sha256": bindings, "script_sha256": scripts,
                    "from_environment": original["environment"], "to_environment": current,
                    "baseline_fits": baseline, "new_target_pids": new_pids,
                    "completed_evaluations": evaluations,
                    "scientific_settings_changed": [], "hardware_changed": ["gpu.name", "gpu.memory_mib"],
                    "evaluation_plan": "All8B matched conditions generated on80GB with frozen decoding and grader; per-adapter training hardware retained"}
        freeze(manifest_path, existing)
    for receipt_path, receipt in recovered_receipts:
        freeze(receipt_path, receipt)
    print(f"Migration audit passed:755 legacy fits preserved; {len(pending)} 8B fits remaining", flush=True)
    return existing, progress, {k: original_reports[k] for k in evaluations}


def run(args):
    repo, campaign = args.repo.resolve(), args.campaign.resolve()
    verify_source(repo, campaign)
    sys.path.insert(0, str(repo))
    from src import lora_final as final
    from src import lora_train
    migration_dir = campaign / "hardware_migrations" / MIGRATION_NAME
    migration_dir.mkdir(parents=True, exist_ok=True)
    with final.lock_path(campaign).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Campaign runner already active; no duplicate launched")
        start = time.monotonic()
        state = {"status": "auditing", "pid": os.getpid(), "updated_at": now(),
                 "expected_targets": 800, "max_wall_hours_this_invocation": args.max_wall_hours}
        write(migration_dir / "runner_status.json", state)
        try:
            current = lora_train.environment()
            original = read(campaign / "final_protocol.json")
            require_transition(original["environment"], current)
            print("Verified actual GPU:", current["gpu"], flush=True)
            prepared = prepare_unchanged(final, campaign, original, current)
            migration, progress, reports = audit(final, campaign, prepared, migration_dir, current)
        except Exception as error:
            write(migration_dir / "runner_status.json", {**state, "status": "failed", "updated_at": now(),
                  "stage": "audit", "error": f"{type(error).__name__}: {error}"})
            raise
        manifest_path = migration_dir / "migration.json"
        manifest_hash = sha(manifest_path)
        if args.audit_only:
            write(migration_dir / "runner_status.json", {**state, "status": "audit_complete", "updated_at": now()})
            return

        def status(state, **extra):
            value = {"status": state, "pid": os.getpid(), "updated_at": now(), "completed_targets": len(progress),
                     "expected_targets": 800, "completed_models": list(reports),
                     "max_wall_hours_this_invocation": args.max_wall_hours,
                     "hardware_migration_sha256": manifest_hash, "hardware_migration": str(manifest_path), **extra}
            write(migration_dir / "runner_status.json", value)
            write(campaign / "runner_status.json", value)
            return value

        def finish(state):
            summary = {**status(state), "evaluations": reports, "final_test_evaluated": True,
                       "final_test_evaluation_complete": state == "complete", "analysis": original["analysis"],
                       "deviations": [*original["deviations"],
                           "8B first155 adapters trained onA10040GB, remaining45 onA10080GB; all8B conditions generated onA10080GB"],
                       "note": "Frozen scientific settings unchanged; original protocols and755fit artifacts preserved"}
            write(campaign / "final_summary.json", summary)
            print("RUNNER", state, len(progress), "/800", flush=True)

        model = prepared["models"][-1]
        if model["model"] != MODEL:
            raise ValueError("Unexpected model order")
        model_root = campaign / "Qwen3-8B"
        env = dict(os.environ, HF_HOME=str(campaign.parent / model["smoke_campaign"] / "hf-cache"), TOKENIZERS_PARALLELISM="false")
        completed = {(r["model"], r["pid"]) for r in progress}
        try:
            write(campaign / "final_progress.json", progress)
            for pid in migration["new_target_pids"]:
                if (MODEL, pid) in completed:
                    continue
                if time.monotonic() - start >= args.max_wall_hours * 3600:
                    return finish("budget_limit")
                job = {**model, "pid": pid}
                target = model_root / "adapters/personal" / pid
                command = final.development.train_arguments(job, prepared["bundle"], model_root / "adapters")
                if target.exists() and any(target.iterdir()):
                    command += ["--resume-from-checkpoint", str(final.development.resume_checkpoint(target))]
                log = campaign / "logs/Qwen3-8B/training" / f"{pid}.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                status("running", stage="training", current_job=job, current_log=str(log))
                print(f"TRAIN {len(progress)+1}/800 {MODEL} participant={pid} log={log}", flush=True)
                with log.open("a", buffering=1) as stream:
                    subprocess.run([sys.executable, "-u", "-m", "src.lora_train", *command], cwd=repo,
                                   env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
                rel, record, row = validate_fit(final, campaign, prepared, job, current)
                freeze(migration_dir / "new_fits" / f"{pid}.json",
                       {"target": rel, "hardware_migration_sha256": manifest_hash, **record})
                progress.append(row)
                write(campaign / "final_progress.json", progress)
                print(f"DONE {len(progress)}/800", flush=True)
            remaining = args.max_wall_hours * 3600 - (time.monotonic() - start)
            if remaining <= 0:
                return finish("budget_limit")
            log = campaign / "logs/Qwen3-8B/evaluation.log"
            command = final.evaluation_arguments(model, prepared, model_root, remaining)
            output = model_root / "evaluation"
            if output.exists() and any(output.iterdir()):
                command.append("--resume")
            status("running", stage="evaluation", current_model=MODEL, current_log=str(log))
            print("EVALUATE8B: frozen generation/scorer; actual80GB environment", flush=True)
            with log.open("a", buffering=1) as stream:
                subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--repo", str(repo),
                                "--campaign", str(campaign), "--evaluate", *command], cwd=repo, env=env,
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
            evaluation_status = read(output / "evaluation_status.json")
            if evaluation_status["status"] == "budget_limit":
                return finish("budget_limit")
            if evaluation_status["status"] != "complete":
                raise ValueError("8B evaluation is incomplete")
            report = read(output / "comparison.json")
            if report.get("n") != 200 or report.get("mock") is not False or set(report["conditions"]) != set(final.CONDITIONS):
                raise ValueError("Unexpected8B comparison report")
            reports[MODEL] = {"comparison": str(output / "comparison.json"),
                              "comparison_sha256": sha(output / "comparison.json"), "report": report}
            write(campaign / "evaluation_progress.json", reports)
            finish("complete")
        except Exception as error:
            status("failed", error=f"{type(error).__name__}: {error}")
            raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--campaign", required=True, type=Path)
    ap.add_argument("--max-wall-hours", type=float, default=10)
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    args, remaining = ap.parse_known_args()
    if not math.isfinite(args.max_wall_hours) or args.max_wall_hours <= 0 or (remaining and not args.evaluate):
        ap.error("Invalid time budget or arguments")
    if args.evaluate:
        verify_source(args.repo, args.campaign)
        sys.path.insert(0, str(args.repo))
        from lora_a10080_eval import run_evaluation
        manifest_path = args.campaign / "hardware_migrations" / MIGRATION_NAME / "migration.json"
        migration = read(manifest_path)
        for name, digest in migration["script_sha256"].items():
            if name not in SCRIPT_NAMES or sha(Path(__file__).parent / name) != digest:
                raise ValueError("Migration script changed")
        return run_evaluation(remaining, manifest_path, migration)
    return run(args)


if __name__ == "__main__":
    main()

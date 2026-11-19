"""Follow the two authorized AWS jobs, fetch results, validate and merge them.

The already-authorized grounding job is submitted once after zero-shot finishes,
because this account permits one GPU job at a time. No failed jobs are retried.
AWS enforces each submitted runtime cap.
Progress is saved in repair/status.json; final scores in repair/comparison.csv.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT / "scripts"))
from merge_matrix_repair import merge

JOBS = {
    "twin2k-matrixfix-zero-20260908": "persona_summary_zero_shot",
    "twin2k-matrixfix-ground-20260908": "rich_self_report_grounding_summary",
}
RATE = 1.408
STATE = ROOT / "repair/status.json"
GROUND = "twin2k-matrixfix-ground-20260908"
ZERO = "twin2k-matrixfix-zero-20260908"


def save_state(state):
    state["updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    tmp = STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(STATE)


def aws(*args):
    p = subprocess.run(["aws", *args, "--region", "us-east-1", "--output", "json"],
                       check=True, capture_output=True, text=True, timeout=60)
    return json.loads(p.stdout)


def original_run(size, condition):
    suffix = "_fullN" if condition.startswith("rich_") else ""
    return f"qwen3-{size}_{condition}_20260827{suffix}"


def collect(job, desc, condition):
    uri = desc["ModelArtifacts"]["S3ModelArtifacts"]
    folder = ROOT / "outputs" / job
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "model.tar.gz"
    if not archive.exists():
        tmp = folder / "model.tar.gz.part"
        subprocess.run(["aws", "s3", "cp", uri, str(tmp), "--region", "us-east-1",
                        "--only-show-errors"], check=True, timeout=600)
        tmp.replace(archive)
    run_ids = {f"qwen3-{s}_{condition}_{job}" for s in ("0.6b", "1.7b", "4b")}
    with tarfile.open(archive) as tar:
        for member in tar:
            p = Path(member.name.removeprefix("./"))
            if not member.isfile() or len(p.parts) < 3 or p.parts[0] not in {"runs", "results"}:
                continue
            if p.parts[1] not in run_ids:
                continue
            if p.is_absolute() or ".." in p.parts:
                raise ValueError(f"Unsafe artifact path: {p}")
            dst = ROOT / p
            blob = tar.extractfile(member).read()
            if dst.exists() and dst.read_bytes() != blob:
                raise ValueError(f"Refusing to overwrite different local artifact: {dst}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(blob)
    records = []
    for size in ("0.6b", "1.7b", "4b"):
        rid = f"qwen3-{size}_{condition}_{job}"
        merged_id = rid + "_merged122"
        old_id = original_run(size, condition)
        summary_file = ROOT / "results" / merged_id / "summary.json"
        if not summary_file.exists():
            merge(old_id, rid)
        old = json.loads((ROOT / "results" / old_id / "summary.json").read_text())
        corrected = json.loads(summary_file.read_text())
        records.append({
            "method": condition, "model": size,
            "original_accuracy": old["headline_acc_dropped"],
            "corrected_accuracy": corrected["headline_acc_dropped"],
            "delta_pp": corrected["headline_acc_dropped"] - old["headline_acc_dropped"],
            "corrected_worstcase_accuracy": corrected["headline_acc_worstcase"],
            "parse_rate": corrected["parse_rate"], "merged_run_id": merged_id,
        })
    return records


def main(once=False):
    state = json.loads(STATE.read_text()) if STATE.exists() else {"jobs": {}, "comparison": []}
    terminal = {"Completed", "Failed", "Stopped"}
    while True:
        changed = False
        for job, condition in JOBS.items():
            previous = state["jobs"].get(job, {})
            if previous.get("collected") or previous.get("status") in {"Failed", "Stopped"}:
                continue
            try:
                if job == GROUND and state["jobs"].get(ZERO, {}).get("status") != "Completed":
                    if state["jobs"].get(ZERO, {}).get("status") in {"Failed", "Stopped"}:
                        state["jobs"][job] = {"status": "Stopped", "failure_reason": "Not launched because zero-shot did not complete"}
                    else:
                        state["jobs"][job] = {"status": "Queued", "stage": "Waiting for zero-shot to release the GPU"}
                    continue
                try:
                    desc = aws("sagemaker", "describe-training-job", "--training-job-name", job)
                except subprocess.CalledProcessError as exc:
                    absent = "Requested resource not found" in exc.stderr or "Could not find" in exc.stderr
                    if job != GROUND or not absent:
                        raise
                    if previous.get("submission_attempted"):
                        raise RuntimeError("Grounding submission needs inspection; not retrying automatically")
                    request_path = ROOT / "repair/grounding_job_request.json"
                    request = json.loads(request_path.read_text())
                    assert request["TrainingJobName"] == GROUND
                    assert request["ResourceConfig"]["InstanceType"] == "ml.g5.xlarge"
                    assert request["ResourceConfig"]["InstanceCount"] == 1
                    assert request["StoppingCondition"]["MaxRuntimeInSeconds"] <= 43200
                    previous["submission_attempted"] = True
                    state["jobs"][job] = previous
                    save_state(state)
                    aws("sagemaker", "create-training-job", "--cli-input-json", f"file://{request_path}")
                    print(job, "submitted with the authorized 12-hour runtime cap", flush=True)
                    desc = aws("sagemaker", "describe-training-job", "--training-job-name", job)
                status = desc["TrainingJobStatus"]
                row = {
                    "status": status, "stage": desc.get("SecondaryStatus"),
                    "billable_seconds": desc.get("BillableTimeInSeconds"),
                    "training_seconds": desc.get("TrainingTimeInSeconds"),
                    "failure_reason": desc.get("FailureReason"),
                }
                if row["billable_seconds"] is not None:
                    row["training_compute_usd"] = round(row["billable_seconds"] / 3600 * RATE, 4)
                if status != previous.get("status") or row["stage"] != previous.get("stage"):
                    print(job, status, row["stage"], flush=True)
                if status == "Completed":
                    state["comparison"].extend(collect(job, desc, condition))
                    row["collected"] = True
                    print(job, "corrected full-benchmark results validated and saved", flush=True)
                state["jobs"][job] = row
                changed = True
            except Exception as exc:
                # Do not rerun paid work on errors. Preserve progress for a safe resume.
                previous["last_error"] = str(exc)
                state["jobs"][job] = previous
                print(job, "needs attention:", exc, flush=True)
                changed = True
        save_state(state)
        if state["comparison"]:
            with (ROOT / "repair/comparison.csv").open("w") as f:
                writer = csv.DictWriter(f, fieldnames=list(state["comparison"][0]))
                writer.writeheader()
                writer.writerows(state["comparison"])
        if once or all(state["jobs"].get(j, {}).get("collected") or
                       state["jobs"].get(j, {}).get("status") in {"Failed", "Stopped"} for j in JOBS):
            return
        time.sleep(30)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    main(ap.parse_args().once)

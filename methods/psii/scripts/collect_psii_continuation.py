"""Read AWS status and recover complete or partial PSII reruns from durable S3.

Does not start jobs or delete data. Complete replacements are validated and
merged; partial runs remain explicitly partial and cannot enter the main table.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT / "scripts"))
from merge_matrix_repair import merge


def aws(*args):
    p = subprocess.run(["aws", *args, "--region", "us-east-1", "--output", "json"],
                       check=True, capture_output=True, text=True, timeout=60)
    return json.loads(p.stdout)


def recovered_rows(folder):
    rows, costs = {}, []
    for path in sorted((folder / "batches").glob("*.json")):
        raw = path.read_bytes()
        digest = path.stem.split("-", 1)[1]
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Damaged S3 batch: {path.name}")
        batch = json.loads(raw)
        costs.append(batch["cost"])
        for row in batch["rows"]:
            key = (row["pid"], row["item_id"])
            if key in rows and rows[key] != row:
                raise ValueError(f"Conflicting recovered responses: {key}")
            rows[key] = row
    return rows, costs


def write_once(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to overwrite an existing different result: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def main():
    plan = json.loads((ROOT / "repair/psii_plan.json").read_text())
    job = plan["job"]
    desc = aws("sagemaker", "describe-training-job", "--training-job-name", job)
    status = desc["TrainingJobStatus"]
    seconds = desc.get("BillableTimeInSeconds", desc.get("TrainingTimeInSeconds", 0))
    cost = seconds / 3600 * plan["training_rate_usd_per_hour"]
    state = {
        "job": job, "job_status": status, "stage": desc.get("SecondaryStatus"),
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "training_compute_usd": round(cost, 4),
        "remaining_before_other_aws_charges_usd": round(plan["initial_balance_usd"] - cost, 4),
        "failure_reason": desc.get("FailureReason"), "models": [],
    }
    state_path = ROOT / "repair/psii_status.json"
    if status not in {"Completed", "Failed", "Stopped"}:
        state["campaign_status"] = "running"
        state_path.write_text(json.dumps(state, indent=2) + "\n")
        print(json.dumps(state, indent=2))
        return
    folder = ROOT / "outputs" / job / "durable"
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run(["aws", "s3", "sync", plan["durable_s3_uri"] + "/", str(folder),
                    "--region", "us-east-1", "--only-show-errors"], check=True)
    comparisons = []
    for size in plan["models_in_order"]:
        size = size.lower()
        rid = f"qwen3-{size}_psii_demographic_{job}"
        source = folder / rid
        if not source.exists():
            state["models"].append({"model": size, "status": "not_started", "responses": 0})
            continue
        rows, costs = recovered_rows(source)
        expected = plan["expected_responses_per_model"]
        if len(rows) > expected:
            raise ValueError("Recovered more responses than expected")
        target = ROOT / "runs" / rid
        # Full snapshot, if present, must match the acknowledged batch records.
        if (source / "raw.jsonl").exists():
            snapshot = {}
            for line in (source / "raw.jsonl").read_text().splitlines():
                row = json.loads(line)
                key = (row["pid"], row["item_id"])
                if key in snapshot:
                    raise ValueError("Duplicate response in final snapshot")
                snapshot[key] = row
            if snapshot != rows:
                raise ValueError("Final snapshot differs from acknowledged S3 batches")
        blob = ''.join(json.dumps(r) + '\n' for _, r in sorted(rows.items())).encode()
        write_once(target / "raw.jsonl", blob)
        write_once(target / "run_config.json", (source / "run_config.json").read_bytes())
        for name in ("cost.json", "cost.jsonl", "s3_commits.jsonl", "progress.json"):
            if (source / name).exists():
                write_once(target / name, (source / name).read_bytes())
        if not (target / "cost.jsonl").exists():
            write_once(target / "cost.jsonl", ''.join(json.dumps(c) + '\n' for c in costs).encode())
        complete = len(rows) == expected
        entry = {"model": size, "status": "complete" if complete else "partial",
                 "responses": len(rows), "expected_responses": expected, "run_id": rid}
        if complete:
            merged_id = rid + "_merged122"
            summary_file = ROOT / "results" / merged_id / "summary.json"
            if not summary_file.exists():
                merge(plan["original_runs"][size], rid)
            summary = json.loads(summary_file.read_text())
            old = json.loads((ROOT / "results" / plan["original_runs"][size] / "summary.json").read_text())
            entry.update(merged_run_id=merged_id, accuracy=summary["headline_acc_dropped"],
                         worstcase_accuracy=summary["headline_acc_worstcase"], parse_rate=summary["parse_rate"])
            comparisons.append({"model": size, "original_accuracy": old["headline_acc_dropped"],
                "corrected_accuracy": summary["headline_acc_dropped"],
                "change_pp": summary["headline_acc_dropped"] - old["headline_acc_dropped"],
                "worstcase_accuracy": summary["headline_acc_worstcase"], "merged_run_id": merged_id})
        state["models"].append(entry)
    state["campaign_status"] = "complete" if all(x["status"] == "complete" for x in state["models"]) else "stopped_with_saved_partial_data"
    state["collected"] = True
    if comparisons:
        with (ROOT / "repair/psii_comparison.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(comparisons[0]))
            writer.writeheader()
            writer.writerows(comparisons)
    state_path.write_text(json.dumps(state, indent=2) + "\n")
    print(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()

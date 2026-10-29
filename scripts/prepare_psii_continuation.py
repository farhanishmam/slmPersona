"""Stage a reviewable PSII repair job with a $27 budget and durable S3 writes.

Preparation is local. Submission and upload are separate explicit AWS actions.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sagemaker_submit import load_env_file, stage_source_dir

JOB = "twin2k-matrixfix-psii-20260909"
SIZES = ("4B", "0.6B", "1.7B", "8B")


def main():
    load_env_file()
    bucket, region = os.environ["S3_BUCKET"], os.environ["AWS_REGION"]
    prefix = f"s3://{bucket}"
    staging = Path(stage_source_dir(str(ROOT), condition="psii_demographic"))
    expected = json.loads((ROOT / "repair/psii_vector_manifest.json").read_text())
    for short, files in expected.items():
        for name, digest in files.items():
            assert hashlib.sha256((staging / "psii_vectors" / short / name).read_bytes()).hexdigest() == digest
    out = ROOT / "outputs" / JOB
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for p in staging.iterdir():
            tar.add(p, arcname=p.name)
    source_uri = f"{prefix}/{JOB}/source/sourcedir.tar.gz"
    durable_uri = f"{prefix}/durable/{JOB}"
    # Absolute wall-clock cutoff also works if the laptop later goes offline.
    deadline = time.time() + 15.5 * 3600
    request = {
        "TrainingJobName": JOB,
        "AlgorithmSpecification": {
            "TrainingImage": f"763104351884.dkr.ecr.{region}.amazonaws.com/pytorch-training:2.4.0-gpu-py311-cu124-ubuntu22.04-sagemaker",
            "TrainingInputMode": "File",
        },
        "RoleArn": os.environ["SM_ROLE_ARN"],
        "InputDataConfig": [{"ChannelName": "processed", "DataSource": {"S3DataSource": {
            "S3DataType": "S3Prefix", "S3Uri": f"{prefix}/data/matrix-repair-20260908/",
            "S3DataDistributionType": "FullyReplicated"}}}],
        "OutputDataConfig": {"S3OutputPath": f"{prefix}/runs/{JOB}/output/"},
        "ResourceConfig": {"InstanceType": "ml.g5.xlarge", "InstanceCount": 1, "VolumeSizeInGB": 100},
        "StoppingCondition": {"MaxRuntimeInSeconds": 16 * 3600},
        "CheckpointConfig": {"S3Uri": f"{prefix}/checkpoints/{JOB}/"},
        "EnableManagedSpotTraining": False,
        "Environment": {
            "CONDITION": "psii_demographic", "BACKEND": "transformers", "PERSONAS": "all",
            "MODELS": ",".join(f"Qwen/Qwen3-{s}" for s in SIZES),
            "GPU_HOURLY_USD": "1.408", "ITEM_IDS_FILE": "repair/item_ids.json",
            "REQUIRE_CACHED_PSII_VECTORS": "1", "PSII_VECTOR_MANIFEST": "repair/psii_vector_manifest.json",
            "RUN_TAG": JOB, "RUN_DEADLINE_EPOCH": str(deadline), "STOP_ON_FAILURE": "1",
            "DURABLE_RESULTS_S3_URI": durable_uri,
        },
        "HyperParameters": {
            "sagemaker_program": json.dumps("sagemaker_entry.py"),
            "sagemaker_submit_directory": json.dumps(source_uri),
            "sagemaker_job_name": json.dumps(JOB), "sagemaker_region": json.dumps(region),
            "sagemaker_container_log_level": "20",
        },
        "Tags": [{"Key": "project", "Value": "twin2k-slm"}, {"Key": "purpose", "Value": "budgeted-psii-repair"}],
    }
    request_file = ROOT / "repair/psii_job_request.json"
    request_file.write_text(json.dumps(request, indent=2) + "\n")
    plan = {
        "job": JOB, "initial_balance_usd": 27, "training_rate_usd_per_hour": 1.408,
        "hard_runtime_hours": 16, "max_training_compute_usd": 22.528,
        "reserved_for_overhead_usd": 4.472, "soft_deadline_epoch": deadline,
        "models_in_order": list(SIZES), "expected_responses_per_model": 39114,
        "source_archive": str(archive), "source_s3_uri": source_uri,
        "source_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "durable_s3_uri": durable_uri, "request_file": str(request_file),
        "original_runs": {
            "4b": "qwen3-4b_psii_demographic_20260830_all",
            "0.6b": "qwen3-0.6b_psii_demographic_20260827_all",
            "1.7b": "qwen3-1.7b_psii_demographic_20260828_all",
            "8b": "qwen3-8b_psii_demographic_20260831_all",
        },
        "saved_outputs": "Synchronous S3 batch upload after each respondent, plus raw/config/cost snapshots before graceful stop",
    }
    (ROOT / "repair/psii_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()

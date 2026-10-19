"""Submit a twin2k-slm condition as a SageMaker training job.

Adapted from .algoverse/templates/sagemaker_submit.py for this project's
inference pipeline (src.run -> src.grade via sagemaker_entry.py).

Before removing --dry-run and paying for GPU time:
  1. data/processed is synced to S3   (aws s3 ls s3://$S3_BUCKET/data/processed/)
  2. The IAM role in SM_ROLE_ARN exists
  3. For --spot: the spot quota request is approved

Config comes from the environment or ~/.sagemaker.env (loaded automatically):
  AWS_REGION, S3_BUCKET, SM_ROLE_ARN, INSTANCE_TYPE, HF_TOKEN

Usage:
    python sagemaker_submit.py --condition persona_summary_zero_shot --dry-run
    python sagemaker_submit.py --condition persona_summary_zero_shot --limit-personas 2 --limit-items 8
    python sagemaker_submit.py --condition persona_text_zero_shot --spot
"""
import argparse
import os
import shutil
import tempfile
import time
from pathlib import Path

# Their pipeline deps (CPU core) + GPU inference, installed by SageMaker from
# the staged requirements.txt before sagemaker_entry.py runs.
CONTAINER_REQUIREMENTS = """\
datasets
pandas
pyarrow
pyyaml
tiktoken
huggingface_hub
tqdm
matplotlib
tabulate
vllm==0.27.1
"""

# Source upload whitelist — code + prompt assets + cached reflections/routing,
# no data, no runs, no venv.
SOURCE_WHITELIST = (
    "src",
    "scripts",
    "prompts",
    "reflections",
    "routing",
    "psii_vectors",
    "config.yaml",
    "sagemaker_entry.py",
    "repair",
    # grading needs the authors' CSVs (src.grade reads data/raw/..., which is
    # NOT in the processed channel) — 2.3MB, cheap insurance against a job
    # that finishes inference and then dies at the grade step
    "data/raw/LLM_simulation_results/GPT4.1-mini-simulation-llm-vs-human",
    # PSII: demographics + option labels (catalog 214KB, wave1 CSV 5.4MB)
    "data/raw/question_catalog_and_human_response_csv/question_catalog.json",
    "data/raw/question_catalog_and_human_response_csv/wave1_3_response.csv",
)


def load_env_file():
    """Fill os.environ from ~/.sagemaker.env for any unset keys."""
    env_path = Path.home() / ".sagemaker.env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip())


def stage_source_dir(repo_root: str, *, condition: str = "", reflection_cache_dir: str | None = None) -> str:
    """Copy only whitelisted paths to a temp dir; write container requirements."""
    staging = tempfile.mkdtemp(prefix="sm-twin2k-source-")
    for name in SOURCE_WHITELIST:
        if condition:
            if name == "psii_vectors" and not condition.startswith("psii"):
                continue
            if name == "reflections" and (reflection_cache_dir or "grounding" not in condition):
                continue
        src = os.path.join(repo_root, name)
        if not os.path.exists(src):
            continue
        dst = os.path.join(staging, name)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.isdir(src):
            excluded = ["__pycache__", "*.pyc", ".pytest_cache"]
            if name == "repair" and not reflection_cache_dir:
                excluded.append("reflections")
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*excluded))
        else:
            shutil.copy2(src, dst)
    Path(staging, "requirements.txt").write_text(CONTAINER_REQUIREMENTS)
    return staging


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--condition", required=True,
                   help="Condition name from src/conditions.py (e.g. persona_summary_zero_shot)")
    p.add_argument("--backend", default="vllm")
    p.add_argument("--model", default=None,
                   help="HF model id override passed to src.run (e.g. Qwen/Qwen3-4B)")
    p.add_argument("--models", default=None,
                   help="comma-separated HF ids run SEQUENTIALLY in one job "
                        "(e.g. Qwen/Qwen3-0.6B,Qwen/Qwen3-1.7B,Qwen/Qwen3-4B,Qwen/Qwen3-8B); "
                        "one job = one quota slot, container setup paid once")
    p.add_argument("--gpu-usd", type=float, default=None,
                   help="instance $/hr for the cost ledger (default: 1.10 on-demand, 0.40 spot estimate)")
    p.add_argument("--instance", default=None,
                   help="Override instance type (default: INSTANCE_TYPE from env)")
    p.add_argument("--max-hours", type=int, default=12)
    p.add_argument("--spot", action="store_true",
                   help="Use spot (60-70%% cheaper; runs/ is checkpointed to S3 so resume is safe)")
    p.add_argument("--personas", default="pilot", choices=["pilot", "all"],
                   help="pilot = 100-person pre-registered sample (default); all = full N=2058")
    p.add_argument("--limit-personas", type=int, default=None,
                   help="Passthrough smoke-test limit")
    p.add_argument("--limit-items", type=int, default=None,
                   help="Passthrough smoke-test limit")
    p.add_argument("--item-ids-file", default=None, help="Staged JSON item selection (e.g. repair/item_ids.json)")
    p.add_argument("--fresh-routing", action="store_true")
    p.add_argument("--require-cached-reflections", action="store_true")
    p.add_argument("--reflection-cache-dir", default=None)
    p.add_argument("--processed-s3-uri", default=None, help="Isolated corrected data channel")
    p.add_argument("--no-wait", action="store_true")
    p.add_argument("--job-name", default=None)
    p.add_argument("--dry-run", action="store_true", help="Print config without submitting")
    args = p.parse_args()

    load_env_file()
    region = os.environ["AWS_REGION"]
    bucket = os.environ["S3_BUCKET"]
    role_arn = os.environ["SM_ROLE_ARN"]
    instance = args.instance or os.environ.get("INSTANCE_TYPE", "ml.g6.xlarge")

    # SageMaker job names: [a-zA-Z0-9](-*[a-zA-Z0-9])* — no underscores
    tag = f"-ladder{len(args.models.split(','))}" if args.models else ""
    job_name = args.job_name or f"twin2k-{args.condition.replace('_', '-')}{tag}-{int(time.time())}"

    image_uri = (
        f"763104351884.dkr.ecr.{region}.amazonaws.com/"
        f"pytorch-training:2.4.0-gpu-py311-cu124-ubuntu22.04-sagemaker"
    )

    repo_root = os.path.dirname(os.path.abspath(__file__))
    staging_dir = stage_source_dir(repo_root, condition=args.condition,
                                   reflection_cache_dir=args.reflection_cache_dir)

    gpu_usd = args.gpu_usd if args.gpu_usd is not None else (0.40 if args.spot else 1.10)
    environment = {
        "CONDITION": args.condition,
        "BACKEND": args.backend,
        "HF_TOKEN": os.environ.get("HF_TOKEN", ""),
        "GPU_HOURLY_USD": str(gpu_usd),
        "PERSONAS": args.personas,
    }
    if args.model and args.models:
        p.error("use --model or --models, not both")
    if args.model:
        environment["MODEL"] = args.model
    if args.models:
        environment["MODELS"] = args.models
    if args.limit_personas:
        environment["LIMIT_PERSONAS"] = str(args.limit_personas)
    if args.limit_items:
        environment["LIMIT_ITEMS"] = str(args.limit_items)
    if args.item_ids_file:
        environment["ITEM_IDS_FILE"] = args.item_ids_file
    if args.fresh_routing:
        environment["FRESH_ROUTING"] = "1"
    if args.require_cached_reflections:
        environment["REQUIRE_CACHED_REFLECTIONS"] = "1"
    if args.reflection_cache_dir:
        environment["REFLECTION_CACHE_DIR"] = args.reflection_cache_dir
    environment["RUN_TAG"] = job_name
    processed_uri = args.processed_s3_uri or f"s3://{bucket}/data/processed/"
    if not processed_uri.endswith("/"):
        p.error("--processed-s3-uri must end with /")

    print(f"\n{'=' * 60}")
    print(f"  Job:       {job_name}")
    print(f"  Condition: {args.condition}  (backend: {args.backend}, personas: {args.personas})")
    print(f"  Model(s):  {args.models or args.model or 'config.yaml default'}   Ledger rate: ${gpu_usd}/hr")
    print(f"  Instance:  {instance}{' (spot)' if args.spot else ' (on-demand)'}")
    print(f"  Max run:   {args.max_hours}h")
    print(f"  Source:    {staging_dir}")
    print(f"  Data:      {processed_uri}")
    print(f"  Items:     {args.item_ids_file or 'all'}; fresh routing={args.fresh_routing}")
    print(f"  Region:    {region}  Role: {role_arn.rsplit('/', 1)[-1]}")

    if args.dry_run:
        print("\n[dry-run] Not submitting.")
        return

    import boto3
    import sagemaker
    from sagemaker.estimator import Estimator
    from sagemaker.inputs import TrainingInput

    sess = sagemaker.Session(boto_session=boto3.Session(region_name=region))

    estimator = Estimator(
        image_uri=image_uri,
        role=role_arn,
        instance_type=instance,
        instance_count=1,
        volume_size=100,  # GB — model cache + runs; 3B weights are ~7GB
        max_run=args.max_hours * 3600,
        use_spot_instances=args.spot,
        max_wait=(args.max_hours * 3600 + 3600) if args.spot else None,
        # Always checkpoint, not just on spot: runs/ is symlinked into the
        # checkpoint dir by sagemaker_entry.py and synced to S3 continuously,
        # so a multi-hour on-demand job that dies late can be resumed from its
        # raw.jsonl instead of restarting from zero.
        checkpoint_s3_uri=f"s3://{bucket}/checkpoints/{job_name}/",
        sagemaker_session=sess,
        output_path=f"s3://{bucket}/runs/{job_name}/output/",
        base_job_name="twin2k",
        entry_point="sagemaker_entry.py",
        source_dir=staging_dir,
        environment=environment,
        tags=[
            {"Key": "project", "Value": "twin2k-slm"},
            {"Key": "condition", "Value": args.condition},
        ],
    )

    print(f"{'=' * 60}\n")
    estimator.fit(
        inputs={"processed": TrainingInput(
            s3_data=processed_uri,
            s3_data_type="S3Prefix",
            input_mode="File",
        )},
        job_name=job_name,
        wait=not args.no_wait,
        logs="All" if not args.no_wait else None,
    )

    if args.no_wait:
        print("\nSubmitted async. Poll:")
        print(f"  aws sagemaker describe-training-job --training-job-name {job_name} --region {region}")
    else:
        print("\nDone. Pull results:")
        print(f"  aws s3 sync s3://{bucket}/runs/{job_name}/output/ ./outputs/{job_name}/")


if __name__ == "__main__":
    main()

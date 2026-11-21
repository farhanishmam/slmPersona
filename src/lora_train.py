"""Train shared or participant-specific LoRA adapters from a frozen data bundle.

    python -m src.lora_train --bundle data/lora/pilot --mode shared \
        --output outputs/lora/pilot --revision <immutable-HF-commit> --dry-run

Only assistant completions receive loss. Held-out v6 answers never enter this
module. Each personal adapter starts from a fresh, frozen base model. Completed
outputs are immutable; interrupted jobs require an explicit checkpoint and an
identical data/code/package/GPU/training configuration to resume.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import pathlib
import platform
import re
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGES = ("torch", "transformers", "peft", "accelerate", "tokenizers", "numpy", "huggingface_hub")
DEFAULT_TARGETS = ("q_proj", "v_proj")


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_adapter(adapter: pathlib.Path, bundle: pathlib.Path, model: str, revision: str,
                     mode: str | None = None, pid: str | None = None) -> dict:
    """Validate a completed adapter's identity and bytes before evaluation."""
    adapter, bundle = pathlib.Path(adapter), pathlib.Path(bundle)
    config = json.loads((adapter.parent / "training_config.json").read_text())
    result = json.loads((adapter.parent / "training_result.json").read_text())
    expected = {"model": model, "model_revision": revision,
                "manifest_sha256": sha256(bundle / "manifest.json")}
    if mode is not None:
        expected["mode"] = mode
    if pid is not None:
        expected["pid"] = str(pid)
    if result.get("status") != "complete" or any(config.get(k) != v or result.get(k) != v for k, v in expected.items()):
        raise ValueError("Adapter model, dataset, participant, mode or completion status does not match this evaluation")
    if result.get("config_sha256") != canonical_hash(config):
        raise ValueError("Adapter training configuration has changed since training")
    files = {p.name: sha256(p) for p in sorted(adapter.iterdir()) if p.is_file()}
    if not files or files != result.get("adapter_sha256"):
        raise ValueError("Adapter files have changed since training")
    return config


def validate_messages(row: dict) -> list[dict[str, str]]:
    messages = row.get("messages")
    if not isinstance(messages, list) or [m.get("role") for m in messages] != ["system", "user", "assistant"]:
        raise ValueError("Each training example needs exactly system, user, assistant messages")
    if any(not isinstance(m.get("content"), str) or not m["content"].strip() for m in messages):
        raise ValueError("Training messages must contain nonempty text")
    if not str(row.get("pid", "")) or not str(row.get("qid", "")):
        raise ValueError("Each training example needs pid and qid")
    return messages


def encode_example(row: dict, tokenizer, max_length: int) -> dict | None:
    """Match inference's no-thinking prefix; mask it and every padding token.

    Build the prefix and completion separately so an assistant template cannot
    insert an additional thinking block into a human training answer. No input
    or target is truncated. None means the complete example exceeded the limit.
    """
    messages = validate_messages(row)
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    answer = tokenizer.encode(messages[-1]["content"], add_special_tokens=False)
    if not prefix or not answer or tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer produced an empty prefix/answer or has no end-of-turn token")
    # eos_token_id is Qwen3's <|im_end|>. Only add it if the supplied completion
    # did not already contain it; real user answers are validated as plain text.
    if answer[-1] != tokenizer.eos_token_id:
        answer.append(tokenizer.eos_token_id)
    ids = prefix + answer
    if len(ids) > max_length:
        return None
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": [-100] * len(prefix) + answer}


def encode_rows(rows: list[dict], tokenizer, max_length: int, max_skip_fraction: float) -> tuple[list, dict]:
    if not rows:
        raise ValueError("Cannot train or validate on an empty dataset")
    encoded, skipped = [], []
    for row in rows:
        item = encode_example(row, tokenizer, max_length)
        if item is None:
            skipped.append({"pid": str(row["pid"]), "qid": str(row["qid"])})
        else:
            encoded.append(item)
    report = {"input_rows": len(rows), "used_rows": len(encoded), "overlength_rows": len(skipped),
              "overlength_examples": skipped, "max_length": max_length}
    if not encoded or len(skipped) / len(rows) > max_skip_fraction:
        raise ValueError(f"Overlength examples: {len(skipped)}/{len(rows)}; limit is {max_skip_fraction:.1%}. "
                         "Increase --max-length or prepare an explicitly smaller profile; no text was truncated.")
    return encoded, report


def padded_batch(features: list[dict], pad_token_id: int) -> dict:
    """Right-pad lists, keeping genuine EOS labels even if pad and EOS coincide."""
    width = max(len(f["input_ids"]) for f in features)
    result = {"input_ids": [], "attention_mask": [], "labels": []}
    for f in features:
        n = width - len(f["input_ids"])
        result["input_ids"].append(f["input_ids"] + [pad_token_id] * n)
        result["attention_mask"].append(f["attention_mask"] + [0] * n)
        result["labels"].append(f["labels"] + [-100] * n)
    return result


class CompletionCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        import torch
        return {k: torch.tensor(v, dtype=torch.long)
                for k, v in padded_batch(features, self.pad_token_id).items()}


def training_targets(manifest: dict, mode: str, pids: list[str] | None) -> list[tuple[str, str | None]]:
    if mode == "shared":
        if pids:
            raise ValueError("--pid applies only to personal adapters")
        return [("shared", None)]
    allowed = [str(x) for x in manifest["evaluation_pids"]]
    selected = [str(p) for p in pids] if pids else allowed
    if not selected or len(selected) != len(set(selected)) or any(p not in allowed for p in selected):
        raise ValueError("Personal pids must be unique members of manifest.evaluation_pids")
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", p) for p in selected):
        raise ValueError("Unsafe participant identifier")
    return [(f"personal/{pid}", pid) for pid in selected]


def validate_rows(train: list[dict], validation: list[dict], manifest: dict, mode: str, pid: str | None) -> None:
    if not train or not validation:
        raise ValueError("Every adapter needs nonempty train and validation data")
    excluded = {str(q) for q in manifest.get("excluded_evaluation_qids", [])}
    for row in train + validation:
        validate_messages(row)
        qid = str(row["qid"])
        context = row.get("context_qids", [])
        if not isinstance(context, list):
            raise ValueError("context_qids must be a list")
        context = {str(q) for q in context}
        if qid in excluded or context & excluded:
            raise ValueError("Held-out evaluation question appears in training target or profile context")
        if qid in context:
            raise ValueError("Training target appears in its own profile context")
        if mode == "personal" and context:
            raise ValueError("Personal adapters must train without persona context")
    tkeys = {(str(r["pid"]), str(r["qid"])) for r in train}
    vkeys = {(str(r["pid"]), str(r["qid"])) for r in validation}
    if tkeys & vkeys:
        raise ValueError("Question identities overlap between training and validation")
    if mode == "shared":
        train_pids = {str(x) for x in manifest["splits"]["train"]}
        val_pids = {str(x) for x in manifest["splits"]["validation"]}
        test_pids = {str(x) for x in manifest["splits"]["test"]}
        if train_pids & val_pids or (train_pids | val_pids) & test_pids:
            raise ValueError("Participant splits overlap")
        if not {p for p, _ in tkeys} <= train_pids or not {p for p, _ in vkeys} <= val_pids:
            raise ValueError("Shared training/validation contains a participant outside its split")
    elif any(str(r["pid"]) != pid for r in train + validation):
        raise ValueError("A personal adapter may use only its own participant's training data")


def environment() -> dict:
    from src import provenance
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    # Hash the executed sources, including uncommitted edits, rather than relying
    # only on a Git commit (Colab source uploads may not contain .git).
    source = {p.name: sha256(p) for p in sorted((ROOT / "src").glob("lora_*.py"))}
    source["prompts_v6.py"] = sha256(ROOT / "src" / "prompts_v6.py")
    return {"python": platform.python_version(), "packages": versions,
            "gpu": provenance.gpu_info(), "source_sha256": source}


def ensure_run_directory(target_dir: pathlib.Path, config: dict, checkpoint: pathlib.Path | None) -> None:
    """Never overwrite a run; explicit resume must be from this run's checkpoint."""
    config_path = target_dir / "training_config.json"
    if checkpoint is None:
        if target_dir.exists() and any(target_dir.iterdir()):
            raise FileExistsError(f"{target_dir} is nonempty. Use a fresh output or an explicit checkpoint resume.")
        target_dir.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
        return
    if (target_dir / "training_result.json").exists() or (target_dir / "adapter").exists():
        raise FileExistsError(f"{target_dir} already has final output; use a new run")
    if not config_path.exists() or json.loads(config_path.read_text()) != config:
        raise ValueError("Resume configuration mismatch: data, model, source, packages, GPU or training settings changed")
    checkpoint = checkpoint.resolve()
    expected_parent = (target_dir / "checkpoints").resolve()
    if checkpoint.parent != expected_parent or not re.fullmatch(r"checkpoint-\d+", checkpoint.name):
        raise ValueError("Resume checkpoint must be one of this run's checkpoints/checkpoint-N directories")
    required = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "adapter_config.json")
    if not checkpoint.is_dir() or any(not (checkpoint / name).is_file() for name in required):
        raise ValueError("Checkpoint is missing trainer, optimizer, scheduler or adapter state")
    if not (checkpoint / "adapter_model.safetensors").is_file():
        raise ValueError("Checkpoint is missing adapter weights")
    if not any(checkpoint.glob("rng_state*.pth")):
        raise ValueError("Checkpoint is missing RNG state")


def hyperparameters(args) -> dict:
    keys = ("epochs", "max_steps", "batch_size", "gradient_accumulation", "learning_rate", "max_length",
            "rank", "alpha", "dropout", "seed", "dtype", "device", "save_steps", "max_skip_fraction")
    return {**{k: getattr(args, k) for k in keys}, "target_modules": list(DEFAULT_TARGETS),
            "loss": "assistant_completion_only", "enable_thinking": False,
            "gradient_checkpointing": True, "optim": "adamw_torch", "warmup_ratio": 0.03}


def train_one(args, target_dir: pathlib.Path, config: dict, train_rows: list[dict], val_rows: list[dict], checkpoint):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU. Use --dry-run for CPU data/config validation.")
    if args.device == "cuda" and args.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support bfloat16; use --dtype float16 for a new run")
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    train_data, train_report = encode_rows(train_rows, tokenizer, args.max_length, args.max_skip_fraction)
    val_data, val_report = encode_rows(val_rows, tokenizer, args.max_length, args.max_skip_fraction)
    ensure_run_directory(target_dir, config, checkpoint)
    (target_dir / "tokenization_report.json").write_text(json.dumps({"train": train_report, "validation": val_report}, indent=2) + "\n")

    # A fresh base per call is deliberate: no optimizer, LoRA or RNG state from
    # another person's fit is allowed to leak into this person's adapter.
    base = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
                                               torch_dtype=getattr(torch, args.dtype), attn_implementation="sdpa")
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM, r=args.rank,
                                          lora_alpha=args.alpha, lora_dropout=args.dropout,
                                          target_modules=list(DEFAULT_TARGETS), bias="none",
                                          revision=args.revision))
    model.enable_input_require_grads()
    trainable, total = model.get_nb_trainable_parameters()
    settings = TrainingArguments(
        output_dir=str(target_dir / "checkpoints"), num_train_epochs=args.epochs,
        max_steps=args.max_steps, learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=args.dtype == "bfloat16", fp16=args.dtype == "float16", tf32=False,
        use_cpu=args.device == "cpu",
        eval_strategy="steps", eval_steps=args.save_steps, save_strategy="steps", save_steps=args.save_steps,
        save_total_limit=2, logging_steps=1, report_to="none", optim="adamw_torch",
        warmup_ratio=0.03, seed=args.seed, data_seed=args.seed, remove_unused_columns=False,
        label_names=["labels"], dataloader_num_workers=0, prediction_loss_only=True,
    )
    trainer = Trainer(model=model, args=settings, train_dataset=train_data, eval_dataset=val_data,
                      data_collator=CompletionCollator(tokenizer.pad_token_id), processing_class=tokenizer)
    result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    metrics = trainer.evaluate()
    if not math.isfinite(float(metrics.get("eval_loss", float("nan")))):
        raise RuntimeError("Non-finite validation loss; refusing to publish an adapter")
    adapter = target_dir / "adapter"
    model.save_pretrained(adapter, safe_serialization=True)
    tokenizer.save_pretrained(adapter)
    output = {"status": "complete", "mode": args.mode, "pid": config["pid"], "model": args.model,
              "model_revision": args.revision, "manifest_sha256": config["manifest_sha256"],
              "config_sha256": canonical_hash(config), "trainable_parameters": trainable,
              "total_parameters": total, "train_metrics": result.metrics, "validation_metrics": metrics,
              "adapter_sha256": {p.name: sha256(p) for p in sorted(adapter.iterdir()) if p.is_file()},
              "selection": "final checkpoint at prespecified budget; no evaluation-set selection",
              "deviations": config["deviations"]}
    (target_dir / "training_result.json").write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    del trainer, model, base, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return output


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bundle", required=True, type=pathlib.Path)
    ap.add_argument("--mode", choices=("shared", "personal"), required=True)
    ap.add_argument("--output", required=True, type=pathlib.Path)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--revision", required=True, help="immutable 40-character Hugging Face model commit")
    ap.add_argument("--pid", action="append", help="one personal participant; repeat for a selected group")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1, help="positive value overrides epochs; use 2 for smoke")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--gradient-accumulation", type=int, default=8)
    ap.add_argument("--learning-rate", type=float, default=2e-4)
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="CPU/float32 is for tiny plumbing tests")
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--max-skip-fraction", type=float, default=0.05)
    ap.add_argument("--resume-from-checkpoint", type=pathlib.Path)
    ap.add_argument("--dry-run", action="store_true", help="verify bundle, splits and rows without model downloads or writes")
    return ap


def main(argv: list[str] | None = None):
    from src.lora_data import load_manifest, read_jsonl
    ap = parser()
    args = ap.parse_args(argv)
    if not re.fullmatch(r"[a-fA-F0-9]{40}", args.revision):
        ap.error("--revision must be a full immutable 40-character model commit, not main or a tag")
    args.revision = args.revision.lower()
    if args.device == "cpu" and args.dtype != "float32":
        ap.error("CPU plumbing tests require --dtype float32")
    if (min(args.epochs, args.batch_size, args.gradient_accumulation, args.learning_rate,
            args.max_length, args.rank, args.alpha, args.save_steps) <= 0 or
            args.max_steps == 0 or args.max_steps < -1 or not 0 <= args.dropout < 1 or
            not 0 <= args.max_skip_fraction < 1):
        ap.error("Training sizes/rates must be positive; dropout and skip fraction must be in [0,1)")
    manifest = load_manifest(args.bundle)
    targets = training_targets(manifest, args.mode, args.pid)
    if args.resume_from_checkpoint and len(targets) != 1:
        ap.error("Checkpoint resume requires exactly one target (use --pid for personal mode)")
    env = environment()
    reports = []
    for name, pid in targets:
        train_path, val_path = (args.bundle / name / f"{split}.jsonl" for split in ("train", "validation"))
        train_rows, val_rows = list(read_jsonl(train_path)), list(read_jsonl(val_path))
        validate_rows(train_rows, val_rows, manifest, args.mode, pid)
        config = {"schema_version": 1, "mode": args.mode, "pid": pid, "model": args.model,
                  "model_revision": args.revision, "manifest_sha256": sha256(args.bundle / "manifest.json"),
                  "training_data_sha256": sha256(train_path), "validation_data_sha256": sha256(val_path),
                  "hyperparameters": hyperparameters(args), "environment": env,
                  "deviations": [*manifest.get("deviations", []), "Supervised LoRA, not original zero-shot protocol",
                                 "Training and validation use only non-evaluation persona questions",
                                 "Transformers training/inference; compare to matched regenerated baselines"]}
        if args.dry_run:
            report = {"target": name, "train_rows": len(train_rows), "validation_rows": len(val_rows),
                      "output": str(args.output / name), "config_sha256": canonical_hash(config),
                      "status": "data_verified_only; tokenization and GPU training not exercised"}
        else:
            report = train_one(args, args.output / name, config, train_rows, val_rows, args.resume_from_checkpoint)
        reports.append(report)
        print(json.dumps(report, sort_keys=True))
    return reports


if __name__ == "__main__":
    main()

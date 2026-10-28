"""Matched LoRA controls, append-only generation, and unchanged team v6 scoring.

Run all conditions in one environment. `profile` is the bounded profile in the
bundle, NOT the published full-text baseline. Mock runs are plumbing tests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re

from src import prompts_v6, provenance

CONDITIONS = ("empty", "profile", "shared", "personal", "shuffled")
ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def derangement(pids, seed):
    """A seeded random cycle: every donor differs, each donor is used once."""
    if len(pids) < 2 or len(set(pids)) != len(pids):
        raise ValueError("Shuffled control requires at least two unique participants")
    order = sorted(pids)
    random.Random(seed).shuffle(order)
    return dict(zip(order, order[1:] + order[:1]))


def guard_output(output, identity, resume=False):
    output = Path(output)
    path = output / "experiment.json"
    if output.exists() and any(output.iterdir()):
        if not resume or not path.is_file():
            raise ValueError("Output exists; choose a fresh output or explicitly --resume the same experiment")
        if json.loads(path.read_text()) != identity:
            raise ValueError("Resume rejected: data, adapters, code, model, settings or environment changed")
    else:
        output.mkdir(parents=True, exist_ok=True)
        write_json(path, identity)


def load_done(path, expected):
    """Fail closed on torn/duplicate/foreign rows rather than quietly drop data."""
    done = set()
    if Path(path).exists():
        for number, line in enumerate(Path(path).read_text().splitlines(), 1):
            try:
                row = json.loads(line)
                key = (str(row["pid"]), int(row["request_order"]))
                if key not in expected or key in done or row["qid"] != expected[key]:
                    raise ValueError("duplicate, unexpected, or mismatched request")
                if not isinstance(row["raw_output"], str):
                    raise ValueError("raw_output must be text")
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"Invalid saved record {path}:{number}; preserve it and start a new output") from exc
            done.add(key)
    return done


def source_hashes():
    from src.lora_data import hash_file
    paths = sorted((ROOT / "src").glob("lora_*.py"))
    paths += [ROOT / "src" / name for name in ("prompts_v6.py", "score_v6.py", "v6_core.py")]
    return {str(p.relative_to(ROOT)): hash_file(p) for p in paths}


def adapter_inventory(adapters, conditions, pids, bundle, model, revision):
    from src.lora_data import hash_file
    from src.lora_train import validate_adapter
    paths = {}
    if "shared" in conditions:
        paths["shared"] = Path(adapters) / "shared" / "adapter"
    if {"personal", "shuffled"} & set(conditions):
        paths.update({pid: Path(adapters) / "personal" / pid / "adapter" for pid in pids})
    inventory = {}
    for key, path in paths.items():
        validate_adapter(path, bundle, model, revision,
                         mode="shared" if key == "shared" else "personal",
                         pid=None if key == "shared" else key)
        inventory[key] = {str(p.relative_to(path.parent)): hash_file(p)
                          for p in sorted(path.parent.rglob("*"))
                          if p.is_file() and (path in p.parents or p.parent == path.parent)}
    return paths, inventory


class Generator:
    def __init__(self, model, revision, dtype, max_context, backend):
        self.backend, self.max_context = backend, max_context
        self.active = None
        if backend == "mock":
            from src.backends import MockBackend
            self.mock = MockBackend()
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
        if not torch.cuda.is_available():
            raise RuntimeError("Real evaluation requires a CUDA runtime; use --backend mock for CPU plumbing")
        set_seed(42)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, revision=revision, torch_dtype=getattr(torch, dtype), attn_implementation="sdpa",
        ).to("cuda").eval()
        native = getattr(self.model.config, "max_position_embeddings", max_context)
        self.max_context = min(max_context, native)

    def select(self, adapter):
        key = str(adapter) if adapter else None
        if key == self.active or self.backend == "mock":
            return
        if self.active is not None:
            self.model = self.model.unload()
        if adapter is not None:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(adapter), is_trainable=False)
        self.model.eval()
        self.active = key

    def generate(self, system, user, max_tokens):
        if self.backend == "mock":
            # The profile contains old question response contracts; a plumbing
            # stub should answer the new question, not match those old strings.
            question_text = user.split("\n\nNew Survey Question:\n", 1)[-1]
            return self.mock.generate([(system, question_text)], max_tokens)[0].text
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        tokens = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        length = tokens.input_ids.shape[1]
        if length + max_tokens > self.max_context:
            raise ValueError(f"Prompt needs {length}+{max_tokens} tokens; limit {self.max_context}. No truncation allowed")
        with self.torch.inference_mode():
            result = self.model.generate(**tokens, max_new_tokens=max_tokens, do_sample=False,
                                         pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(result[0, length:], skip_special_tokens=True).strip()


def summarize(output, conditions, pids, mock=False):
    """Paired bootstrap only on the exact registered cohort, never intersections."""
    import numpy as np
    import pandas as pd
    from src import score_v6
    tables = {}
    for condition in conditions:
        table = pd.read_csv(output / "results" / condition / "scoring_v6" / "participant_summary.csv",
                            dtype={"pid": str}).set_index("pid")
        if table.index.has_duplicates or set(table.index) != set(pids):
            raise ValueError("Scored participant coverage differs from the registered evaluation cohort")
        tables[condition] = table.loc[pids]
    comparisons = []
    for left, right in (("shared", "profile"), ("personal", "empty"), ("personal", "shuffled"),
                        ("personal", "profile"), ("shared", "personal")):
        if left not in tables or right not in tables:
            continue
        if not np.array_equal(tables[left].human_accuracy, tables[right].human_accuracy):
            raise ValueError("Human benchmark mismatch across conditions")
        delta = (tables[left].model_accuracy - tables[right].model_accuracy).to_numpy()
        lo, hi = score_v6.ci95(score_v6.bootstrap_means({"delta": delta})["delta"])
        comparisons.append({"left": left, "right": right, "n": len(pids),
                            "delta_pp": float(100 * delta.mean()),
                            "ci95_low_pp": float(100 * lo), "ci95_high_pp": float(100 * hi)})
    report = {"mock": mock, "n": len(pids), "conditions": {
        key: float(100 * value.model_accuracy.mean()) for key, value in tables.items()},
        "paired_contrasts": comparisons,
        "notes": ["Mock outputs are plumbing tests, not research results." if mock else
                  "Small pilots validate execution; they do not establish an efficacy claim.",
                  "Profile is a bounded non-evaluation Q/A profile, not the published full-text baseline.",
                  "Personal adapters use test participants' permitted background responses; shared adapter does not.",
                  "Frozen v6 targets Wave1-3 answers; Wave4 responses provide the human retest benchmark.",
                  "Pointwise participant bootstrap CIs; not corrected for multiple comparisons."]}
    write_json(output / "comparison.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--adapters", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--wave-dir", type=Path, default=ROOT / "data/raw/wave_split/chunks")
    parser.add_argument("--mapping", type=Path, default=ROOT / "data/raw/LLM_simulation_results/wave4_formatted_to_catalog_mapping.json")
    parser.add_argument("--max-context", type=int, default=8192)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--backend", choices=("mock", "transformers"), default="transformers")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision must be an immutable 40-character model commit SHA")
    if len(set(args.conditions)) != len(args.conditions) or args.max_context <= 0:
        parser.error("Conditions must be unique and max-context positive")
    from src.lora_data import load_manifest, hash_file
    from src import score_v6
    manifest = load_manifest(args.bundle)
    pids = [str(pid) for pid in manifest["evaluation_pids"]]
    if not pids or len(pids) != len(set(pids)):
        raise ValueError("Bundle must register nonempty unique evaluation_pids")
    personas = json.loads((args.bundle / "eval/personas.json").read_text())
    donor = derangement(pids, manifest["seed"]) if "shuffled" in args.conditions else {}
    paths, inventory = {}, {}
    if args.backend != "mock" and set(args.conditions) & {"shared", "personal", "shuffled"}:
        if args.adapters is None:
            parser.error("Adapter conditions require --adapters")
        paths, inventory = adapter_inventory(args.adapters, args.conditions, pids, args.bundle, args.model, args.revision)
    current = provenance.collect(ROOT, args.wave_dir)
    cohort = score_v6.load_cohort(str(args.wave_dir), str(args.mapping))
    if not set(pids) <= set(cohort.people):
        raise ValueError("Evaluation IDs missing from scoring dataset")
    data_hashes = {p.name: hash_file(p) for p in sorted(args.wave_dir.glob("*.parquet"))}
    data_hashes["mapping"] = hash_file(args.mapping)
    # Verify scoring inputs are the same source chunks from which the bundle was prepared.
    source_files = manifest.get("source_sha256", {})
    if source_files:
        expected_sources = {Path(k).name: v for k, v in source_files.items()}
        if {k: v for k, v in data_hashes.items() if k.endswith(".parquet")} != expected_sources:
            raise ValueError("Scoring dataset differs from the bundle's source chunks")
    from src.lora_train import environment as training_environment
    identity_environment = training_environment()
    if args.backend != "mock":
        for path in paths.values():
            trained = json.loads((path.parent / "training_config.json").read_text())
            if trained["hyperparameters"]["dtype"] != args.dtype:
                raise ValueError("Training/evaluation dtype mismatch; use the registered dtype")
            if trained["environment"] != identity_environment:
                raise ValueError("Training/evaluation code, package, Python or GPU environment differs")
    identity = {"schema_version": 1, "bundle_sha256": hash_file(args.bundle / "manifest.json"),
                "data_sha256": data_hashes, "model": args.model, "model_revision": args.revision,
                "conditions": args.conditions, "pids": pids, "donor_map": donor,
                "dtype": args.dtype, "max_context": args.max_context, "backend": args.backend,
                "adapter_files": inventory, "source_sha256": source_hashes(),
                "environment": identity_environment,
                "dataset_revision": manifest["dataset_revision"], "mock": args.backend == "mock"}
    guard_output(args.output, identity, args.resume)
    generator = Generator(args.model, args.revision, args.dtype, args.max_context, args.backend)
    for condition in args.conditions:
        run_dir = args.output / "runs" / condition
        run_dir.mkdir(parents=True, exist_ok=True)
        config = {"run_id": condition, "condition": "lora_" + condition,
                  "model": args.model, "model_revision": args.revision, "backend": args.backend,
                  "engine": {"transformers": {"dtype": args.dtype}},
                  "elicitation": "v6_per_question", "temperature": 0.0, "cot": False,
                  "experiment_sha256": digest(identity)}
        config_path = run_dir / "run_config.json"
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise ValueError("Run configuration mismatch")
        if not config_path.exists():
            write_json(config_path, config)
            provenance.record_session(run_dir, dict(current))
        expected = {(pid, i): item["question"]["QuestionID"] for pid in pids
                    for i, item in enumerate(cohort.people[pid].items)}
        raw = run_dir / "raw.jsonl"
        done = load_done(raw, expected)
        with raw.open("a") as stream:
            for pid in pids:
                adapter_key = "shared" if condition == "shared" else donor.get(pid) if condition == "shuffled" else pid
                generator.select(paths.get(adapter_key) if condition in {"shared", "personal", "shuffled"} else None)
                persona = personas[pid] if condition in {"profile", "shared"} else ""
                for order, item in enumerate(cohort.people[pid].items):
                    if (pid, order) in done:
                        continue
                    question = prompts_v6.remove_answers(item["question"])
                    system, user = prompts_v6.render(persona, question, item.get("context_text", ""))
                    reply = generator.generate(system, user, prompts_v6.max_tokens_for(question))
                    row = {"pid": pid, "request_order": order, "qid": question["QuestionID"],
                           "item_id": f"v6_{order}", "raw_output": reply,
                           "adapter_donor": donor[pid] if condition == "shuffled" else None}
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                print(f"{condition}: finished participant {pid}", flush=True)
        if load_done(raw, expected) != set(expected):
            raise ValueError("Incomplete generation; scoring refused")
        scored = args.output / "results" / condition / "scoring_v6"
        marker = run_dir / "score_complete.json"
        raw_sha = hash_file(raw)
        if marker.exists():
            saved = json.loads(marker.read_text())
            if saved["raw_sha256"] != raw_sha or any(
                    not (scored / name).is_file() or hash_file(scored / name) != sha
                    for name, sha in saved["files"].items()):
                raise ValueError("Scored artifacts changed; use a fresh output")
        else:
            if scored.exists():
                raise ValueError("Partial scoring output exists; preserve it and score into a new directory")
            score_v6.score_run(condition, args.output / "runs", args.output / "results", cohort=cohort)
            write_json(marker, {"raw_sha256": raw_sha, "files": {
                p.name: hash_file(p) for p in scored.iterdir() if p.is_file()}})
    report = summarize(args.output, args.conditions, pids, args.backend == "mock")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

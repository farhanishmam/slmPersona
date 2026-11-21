"""Completed evaluation reuse must validate inputs and artifacts without writes."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.lora_a10080_verify import verify_completed_evaluation
from src import lora_data, lora_development, lora_eval, lora_train, score_v6


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def snapshot(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def complete(tmp_path, monkeypatch):
    campaign = tmp_path / "campaign"
    bundle = campaign / "bundle"
    evaluation = campaign / "Qwen3-0.6B/evaluation"
    adapters = evaluation.parent / "adapters"
    pids = ["a", "b"]
    model = {"model": "Qwen/Qwen3-0.6B", "revision": "a" * 40, "epochs": 3, "learning_rate": 2e-4}
    env = {"python": "3.11.15", "packages": {"torch": "2.8.0"}, "source_sha256": {"fixture": "f" * 64},
           "gpu": [{"name": "NVIDIA A100-SXM4-40GB", "memory_mib": 40960, "driver": "580.82.07"}]}
    wave_dir = tmp_path / "waves"
    wave_dir.mkdir()
    chunk = wave_dir / "chunk.parquet"
    chunk.write_bytes(b"frozen-source-fixture")
    mapping = tmp_path / "mapping.json"
    write(mapping, {"fixture": True})
    for pid in pids:
        for split in ("train", "validation"):
            path = bundle / "personal" / pid / (split + ".jsonl")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{}\n')
    manifest = {"schema_version": 1, "evaluation_pids": pids, "cohort_role": "evaluation",
                "allowed_conditions": ["empty", "personal", "shuffled"], "seed": 42,
                "dataset_revision": lora_data.DATASET_REVISION,
                "source_sha256": {str(chunk): lora_data.hash_file(chunk)},
                "files": {str(p.relative_to(bundle)): lora_data.hash_file(p) for p in bundle.rglob("*") if p.is_file()}}
    write(bundle / "manifest.json", manifest)
    for pid in pids:
        target = adapters / "personal" / pid
        adapter = target / "adapter"
        adapter.mkdir(parents=True)
        (adapter / "adapter_model.safetensors").write_bytes(b"weights")
        args = lora_train.parser().parse_args(lora_development.train_arguments({**model, "pid": pid}, bundle, adapters))
        config = {"mode": "personal", "pid": pid, "model": model["model"], "model_revision": model["revision"],
                  "manifest_sha256": lora_data.hash_file(bundle / "manifest.json"), "environment": env,
                  "hyperparameters": lora_train.hyperparameters(args),
                  "training_data_sha256": lora_data.hash_file(bundle / "personal" / pid / "train.jsonl"),
                  "validation_data_sha256": lora_data.hash_file(bundle / "personal" / pid / "validation.jsonl")}
        write(target / "training_config.json", config)
        result = {key: config[key] for key in ("mode", "pid", "model", "model_revision", "manifest_sha256")}
        result.update(status="complete", config_sha256=lora_train.canonical_hash(config),
                      adapter_sha256={p.name: lora_data.hash_file(p) for p in adapter.iterdir()})
        write(target / "training_result.json", result)
    conditions = manifest["allowed_conditions"]
    donor = lora_eval.derangement(pids, 42)
    _, inventory = lora_eval.adapter_inventory(adapters, conditions, pids, bundle, model["model"], model["revision"])
    identity = {"schema_version": 1, "bundle_sha256": lora_data.hash_file(bundle / "manifest.json"),
                "data_sha256": {chunk.name: lora_data.hash_file(chunk), "mapping": lora_data.hash_file(mapping)},
                "model": model["model"], "model_revision": model["revision"], "conditions": conditions,
                "pids": pids, "donor_map": donor, "dtype": "bfloat16", "max_context": 8192,
                "backend": "transformers", "adapter_files": inventory, "source_sha256": lora_eval.source_hashes(),
                "environment": env, "dataset_revision": manifest["dataset_revision"], "mock": False}
    write(evaluation / "experiment.json", identity)
    digest = lora_eval.digest(identity)
    cohort = SimpleNamespace(people={pid: SimpleNamespace(items=[{"question": {"QuestionID": "q1"}},
                                                                {"question": {"QuestionID": "q2"}}]) for pid in pids})
    monkeypatch.setattr(score_v6, "load_cohort", lambda *args: cohort)
    def forbidden(*args, **kwargs):
        raise AssertionError("Verifier invoked model/scoring/writing")
    monkeypatch.setattr(lora_eval, "Generator", forbidden)
    monkeypatch.setattr(lora_eval, "score_condition", forbidden)
    monkeypatch.setattr(lora_eval, "summarize", forbidden)
    monkeypatch.setattr(lora_eval, "write_json", forbidden)
    for condition in conditions:
        run = evaluation / "runs" / condition
        write(run / "run_config.json", {"run_id": condition, "condition": "lora_" + condition,
              "model": model["model"], "model_revision": model["revision"], "backend": "transformers",
              "engine": {"transformers": {"dtype": "bfloat16"}}, "elicitation": "v6_per_question",
              "temperature": 0.0, "cot": False, "experiment_sha256": digest})
        rows = [{"pid": pid, "request_order": i, "qid": f"q{i+1}", "raw_output": "1",
                 "adapter_donor": donor[pid] if condition == "shuffled" else None} for pid in pids for i in range(2)]
        (run / "raw.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        scores = evaluation / "results" / condition / "scoring_v6"
        scores.mkdir(parents=True)
        (scores / "participant_summary.csv").write_text("pid,model_accuracy,human_accuracy\na,0.5,0.8\nb,0.75,0.9\n")
        marker = {"condition": condition, "raw_sha256": lora_data.hash_file(run / "raw.jsonl"),
                  "experiment_sha256": digest, "files": {p.name: lora_data.hash_file(p) for p in scores.iterdir()}}
        write(run / "score_complete.json", marker)
        write(scores.parent / "score_complete.json", marker)
    report = {"mock": False, "n": 2, "conditions": {c: 62.5 for c in conditions}, "paired_contrasts": [
        {"left": "personal", "right": c, "n": 2, "delta_pp": 0, "ci95_low_pp": -1, "ci95_high_pp": 1}
        for c in ("empty", "shuffled")]}
    write(evaluation / "comparison.json", report)
    write(evaluation / "evaluation_status.json", {"status": "complete", "experiment_sha256": digest,
          "expected_requests_per_condition": 4, "completed_requests": {c: 4 for c in conditions},
          "comparison_sha256": lora_data.hash_file(evaluation / "comparison.json")})
    expected_report = {"comparison": str(evaluation / "comparison.json"),
                       "comparison_sha256": lora_data.hash_file(evaluation / "comparison.json"), "report": report}
    return {"root": tmp_path, "evaluation": evaluation, "bundle": bundle, "model": model, "pids": pids,
            "expected_environment": env, "wave_dir": wave_dir, "mapping": mapping, "expected_report": expected_report}


def verify(fixture):
    return verify_completed_evaluation(**{k: v for k, v in fixture.items() if k != "root"})


def test_complete_evaluation_is_reused_readonly(complete):
    before = snapshot(complete["root"])
    result = verify(complete)
    assert result["report"] == complete["expected_report"]["report"]
    assert result["files"]["comparison.json"] == complete["expected_report"]["comparison_sha256"]
    assert before == snapshot(complete["root"])


@pytest.mark.parametrize("change", ["environment", "source", "conditions", "incomplete", "counts", "raw_duplicate",
                                    "raw_donor", "raw_missing", "scores", "marker", "adapter", "report", "recorded_report"])
def test_corrupt_or_incomplete_evaluation_is_rejected_without_writes(complete, change):
    evaluation = complete["evaluation"]
    if change in ("environment", "source", "conditions"):
        p = evaluation / "experiment.json"
        doc = json.loads(p.read_text())
        if change == "environment":
            doc["environment"]["gpu"][0]["memory_mib"] = 81920
        elif change == "source":
            doc["source_sha256"] = {}
        else:
            doc["conditions"] = ["empty"]
        write(p, doc)
    elif change in ("incomplete", "counts"):
        p = evaluation / "evaluation_status.json"
        doc = json.loads(p.read_text())
        if change == "incomplete":
            doc["status"] = "budget_limit"
        else:
            doc["completed_requests"]["empty"] -= 1
        write(p, doc)
    elif change.startswith("raw_"):
        p = evaluation / "runs/shuffled/raw.jsonl"
        rows = [json.loads(line) for line in p.read_text().splitlines()]
        if change == "raw_duplicate":
            rows[1] = rows[0]
        elif change == "raw_donor":
            rows[0]["adapter_donor"] = rows[0]["pid"]
        else:
            rows.pop()
        p.write_text("".join(json.dumps(row) + "\n" for row in rows))
    elif change == "scores":
        p = evaluation / "results/empty/scoring_v6/participant_summary.csv"
        p.write_text(p.read_text().replace("0.5", "0.6"))
    elif change == "marker":
        write(evaluation / "results/empty/score_complete.json", {})
    elif change == "adapter":
        (evaluation.parent / "adapters/personal/a/adapter/adapter_model.safetensors").write_bytes(b"changed")
    elif change == "report":
        p = evaluation / "comparison.json"
        doc = json.loads(p.read_text())
        doc["conditions"]["empty"] = 70
        write(p, doc)
    else:
        complete["expected_report"] = copy.deepcopy(complete["expected_report"])
        complete["expected_report"]["report"]["n"] = 3
    before = snapshot(complete["root"])
    with pytest.raises((ValueError, KeyError, FileNotFoundError)):
        verify(complete)
    assert before == snapshot(complete["root"])

"""Audited hardware-migration gate around the unchanged frozen LoRA evaluator.

This external overlay never rewrites the frozen source or an adapter's saved
environment. The only evaluator changes are its training-environment gate and
an additional experiment-identity field. Generation and grading stay verbatim.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path, PurePosixPath
import re


STUDY = "lora-final-paper-holdout-n200-001"
MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
CONDITIONS = ["empty", "personal", "shuffled"]
ENVIRONMENT_GATE = '''            if trained["environment"] != identity_environment:
                raise ValueError("Training/evaluation code, package, Python or GPU environment differs")'''
IDENTITY_GATE = "    guard_output(args.output, identity, args.resume)"


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def value_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _canonical_path(value):
    path = Path(value)
    if not path.is_absolute() or path != path.resolve() or ".." in path.parts:
        raise ValueError("Migration paths must be absolute, canonical, and free of symlinks")
    return path


def _pids(values, count):
    if (not isinstance(values, list) or len(values) != count
            or any(not isinstance(pid, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", pid) for pid in values)
            or len(set(values)) != count):
        raise ValueError("Migration participant inventory differs from the approved count")
    return set(values)


class MigrationGate:
    def __init__(self, manifest_path, migration, argv):
        self.manifest_path = _canonical_path(manifest_path)
        self.manifest_sha = file_sha(self.manifest_path)
        if json.loads(self.manifest_path.read_text()) != migration:
            raise ValueError("Supplied migration differs from the frozen manifest file")
        self.migration = migration
        if migration.get("study") != STUDY or migration.get("model_revision") != REVISION:
            raise ValueError("Migration study or frozen model revision differs")
        self.campaign = _canonical_path(migration["campaign_dir"])
        if self.campaign.name != STUDY:
            raise ValueError("Migration campaign path differs from the registered study")
        self.from_env, self.to_env = migration["from_environment"], migration["to_environment"]
        if (not isinstance(self.from_env, dict) or not isinstance(self.to_env, dict)
                or set(self.from_env) != {"python", "packages", "source_sha256", "gpu"}
                or set(self.to_env) != set(self.from_env)
                or {k: v for k, v in self.from_env.items() if k != "gpu"}
                != {k: v for k, v in self.to_env.items() if k != "gpu"}):
            raise ValueError("Only the registered GPU hardware difference is permitted")
        for env, name, memory in ((self.from_env, "NVIDIA A100-SXM4-40GB", 40960),
                                  (self.to_env, "NVIDIA A100-SXM4-80GB", 81920)):
            if env.get("gpu") != [{"name": name, "memory_mib": memory, "driver": "580.82.07"}]:
                raise ValueError("GPU name, memory, or driver differs from the approved migration")
        hashes = migration.get("script_sha256")
        if not isinstance(hashes, dict):
            raise ValueError("Migration must pin its external script hashes")
        overlay_hashes = [v for k, v in hashes.items() if Path(k).name == Path(__file__).name]
        self.overlay_sha = file_sha(__file__)
        if overlay_hashes != [self.overlay_sha]:
            raise ValueError("Evaluation overlay differs from the frozen migration")
        self.new_pids = _pids(migration["new_target_pids"], 45)
        self.baseline = {}
        all_baseline = migration["baseline_fits"]
        if not isinstance(all_baseline, dict):
            raise ValueError("Malformed baseline fit inventory")
        for relative, record in all_baseline.items():
            path = PurePosixPath(relative)
            if (path.is_absolute() or path.as_posix() != relative or ".." in path.parts or "\\" in relative
                    or len(path.parts) != 4 or path.parts[0] not in {"Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"}
                    or path.parts[1:3] != ("adapters", "personal")
                    or not re.fullmatch(r"[A-Za-z0-9_-]+", path.parts[3])):
                raise ValueError("Malformed or foreign baseline target path")
            if (not isinstance(record, dict) or not _sha(record.get("config_sha256"))
                    or not _sha(record.get("result_sha256")) or not isinstance(record.get("adapter_sha256"), dict)
                    or not record["adapter_sha256"]
                    or any(k in {"", ".", ".."} or Path(k).name != k or not _sha(v)
                           for k, v in record["adapter_sha256"].items())):
                raise ValueError("Malformed baseline hashes")
            if path.parts[0] == "Qwen3-8B":
                self.baseline[path.parts[3]] = record
        if len(self.baseline) != 155 or set(self.baseline) & self.new_pids:
            raise ValueError("Expected 155 existing and 45 new, disjoint 8B fits")
        self.args = self._arguments(argv)
        protocol_path, bundle_path = self.campaign / "final_protocol.json", self.args.bundle / "manifest.json"
        bindings = migration.get("original_files_sha256", {})
        self.protocol_sha, self.bundle_sha = file_sha(protocol_path), file_sha(bundle_path)
        if (bindings.get("final_protocol.json") != self.protocol_sha
                or bindings.get("bundle/manifest.json") != self.bundle_sha):
            raise ValueError("Original frozen protocol or bundle changed")
        protocol = json.loads(protocol_path.read_text())
        models = [model for model in protocol["models"] if model.get("model") == MODEL]
        if (len(models) != 1 or models[0].get("revision") != REVISION
                or models[0].get("epochs") != 3 or models[0].get("learning_rate") != 0.0004):
            raise ValueError("Frozen 8B training recipe differs")
        bundle = json.loads(bundle_path.read_text())
        self.pids = _pids(bundle["evaluation_pids"], 200)
        if self.pids != set(self.baseline) | self.new_pids:
            raise ValueError("Migration has foreign or missing registered participants")
        from src import lora_development, lora_train
        training_args = lora_development.train_arguments(
            {**models[0], "pid": sorted(self.pids)[0]}, self.args.bundle, self.args.adapters)
        self.hyperparameters = lora_train.hyperparameters(lora_train.parser().parse_args(training_args))
        self.checked = {}
        output = self.args.output
        if output.exists() and any(output.iterdir()):
            identity_path = output / "experiment.json"
            if not self.args.resume or not identity_path.is_file():
                raise ValueError("Existing evaluation requires explicit exact-migration resume")
            identity = json.loads(identity_path.read_text())
            saved = identity.get("hardware_migration", {})
            if (saved.get("manifest_sha256") != self.manifest_sha
                    or saved.get("overlay_sha256") != self.overlay_sha
                    or identity.get("environment") != self.to_env):
                raise ValueError("Cannot append to a legacy or different hardware evaluation")

    def _arguments(self, argv):
        parser = argparse.ArgumentParser(add_help=False)
        for name in ("bundle", "adapters", "output", "wave-dir", "mapping"):
            parser.add_argument("--" + name, required=True, type=Path)
        parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
        parser.add_argument("--revision", required=True)
        parser.add_argument("--conditions", nargs="+", required=True)
        parser.add_argument("--dtype", default="bfloat16")
        parser.add_argument("--backend", default="transformers")
        parser.add_argument("--max-context", type=int, default=8192)
        parser.add_argument("--max-wall-seconds", type=float)
        parser.add_argument("--resume", action="store_true")
        args = parser.parse_args(argv)
        if (args.model != MODEL or args.revision != REVISION or args.conditions != CONDITIONS
                or args.dtype != "bfloat16" or args.backend != "transformers" or args.max_context != 8192):
            raise ValueError("Evaluation recipe differs from the frozen 8B protocol")
        for field, expected in {"bundle": self.campaign / "bundle",
                                "adapters": self.campaign / "Qwen3-8B/adapters",
                                "output": self.campaign / "Qwen3-8B/evaluation",
                                "wave_dir": self.campaign.parent / "lora-smoke-001/data/raw/wave_split/chunks",
                                "mapping": self.campaign.parent / "lora-smoke-001/data/raw/LLM_simulation_results/wave4_formatted_to_catalog_mapping.json"}.items():
            if _canonical_path(getattr(args, field)) != expected:
                raise ValueError("Evaluation path differs from the frozen campaign")
        return args

    def validate_training(self, path, trained, current_env):
        if current_env != self.to_env:
            raise ValueError("Actual inference environment differs from the approved 80GB environment")
        path = _canonical_path(path)
        pid = path.parent.name
        if pid not in self.pids or path != self.args.adapters / "personal" / pid / "adapter":
            raise ValueError("Foreign adapter or malformed adapter path")
        if pid in self.checked:
            raise ValueError("Duplicate adapter in hardware migration validation")
        expected_env = self.from_env if pid in self.baseline else self.to_env
        if trained.get("environment") != expected_env:
            raise ValueError("Adapter training environment differs from its registered hardware group")
        expected = {"schema_version": 1, "mode": "personal", "pid": pid, "model": MODEL,
                    "model_revision": REVISION, "manifest_sha256": self.bundle_sha,
                    "hyperparameters": self.hyperparameters,
                    "training_data_sha256": file_sha(self.args.bundle / "personal" / pid / "train.jsonl"),
                    "validation_data_sha256": file_sha(self.args.bundle / "personal" / pid / "validation.jsonl")}
        if any(trained.get(key) != value for key, value in expected.items()):
            raise ValueError("Adapter training identity, recipe, or support data differs from the frozen protocol")
        config_path, result_path = path.parent / "training_config.json", path.parent / "training_result.json"
        if json.loads(config_path.read_text()) != trained:
            raise ValueError("Adapter saved training configuration differs from the inspected configuration")
        if pid in self.baseline:
            record = self.baseline[pid]
            if (file_sha(config_path) != record["config_sha256"]
                    or file_sha(result_path) != record["result_sha256"]
                    or json.loads(result_path.read_text()).get("adapter_sha256") != record["adapter_sha256"]):
                raise ValueError("Existing 40GB adapter configuration or result changed")
        self.checked[pid] = value_sha(expected_env)

    def identity(self, paths, current_env):
        if (current_env != self.to_env or set(paths) != self.pids or set(self.checked) != self.pids
                or file_sha(self.manifest_path) != self.manifest_sha
                or file_sha(self.campaign / "final_protocol.json") != self.protocol_sha
                or file_sha(self.args.bundle / "manifest.json") != self.bundle_sha
                or file_sha(__file__) != self.overlay_sha):
            raise ValueError("Migration identity changed or adapter validation is incomplete")
        return {"study": STUDY, "manifest_sha256": self.manifest_sha, "overlay_sha256": self.overlay_sha,
                "from_environment": self.from_env, "to_environment": self.to_env,
                "adapter_training_environment_sha256": dict(sorted(self.checked.items())),
                "baseline_8b_fits": 155, "new_8b_fits": 45,
                "policy": "Saved training environments stay unchanged; all three evaluation conditions run on the registered A100 80GB."}


def run_evaluation(argv, manifest_path, migration):
    """Evaluate only this approved hardware migration using frozen evaluator code."""
    from src import lora_eval

    gate = MigrationGate(manifest_path, migration, argv)
    source = inspect.getsource(lora_eval.main)
    if source.count(ENVIRONMENT_GATE) != 1 or source.count(IDENTITY_GATE) != 1:
        raise ValueError("Frozen evaluator source does not match the two audited overlay sites")
    source = source.replace(ENVIRONMENT_GATE,
                            "            _migration_validate_training(path, trained, identity_environment)", 1)
    source = source.replace(IDENTITY_GATE,
                            '    identity["hardware_migration"] = _migration_identity(paths, identity_environment)\n'
                            + IDENTITY_GATE, 1)
    namespace = dict(vars(lora_eval))
    namespace.update(_migration_validate_training=gate.validate_training, _migration_identity=gate.identity)
    exec(compile(source, str(Path(__file__).resolve()) + "::audited_frozen_main", "exec"), namespace)
    return namespace["main"](argv)

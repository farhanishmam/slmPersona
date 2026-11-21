"""Build immutable, leakage-checked shared and personal LoRA training bundles.

Only ``wave1_3_persona_json`` supplies training answers. Neither of the
Wave-4 question/answer columns supplies a training or validation target.
The latter columns are inspected only to exclude their QuestionIDs globally.
No model or GPU dependency is needed for preparation; parquet reading needs
pyarrow. See docs/LORA.md for the experimental protocol.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re

from src import prompts_v6

DATASET_REVISION = "f883165a3026fde855dfd448e0cd16443ab257b6"
SCHEMA_VERSION = 1


def hash_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_snapshot(wave_dir: Path, source_hashes: dict[str, str]) -> str:
    """Check known dataset revision evidence without upgrading metadata to proof.

    Older downloads have only repo/revision metadata; newer snapshots also
    register each file's SHA-256. Hash entries may be bare strings or objects
    with a ``sha256`` key (and optional size). A declared hash inventory must
    contain and match every input chunk. The returned evidence label records
    exactly which checks succeeded.
    """
    snapshot = wave_dir.resolve().parents[1] / "download_manifest.json"
    if not snapshot.is_file():
        return "no_snapshot_manifest"
    metadata = json.loads(snapshot.read_text())
    if metadata.get("repo_id") != "LLM-Digital-Twin/Twin-2K-500" or metadata.get("revision") != DATASET_REVISION:
        raise ValueError(f"Dataset snapshot is not the pinned Twin2K revision: {snapshot}")
    files = metadata.get("files")
    if files is None:
        return "snapshot_metadata_only"
    if not isinstance(files, dict):
        raise ValueError(f"Malformed snapshot file hash inventory: {snapshot}")
    for name, actual in source_hashes.items():
        relative = str(Path(name).resolve().relative_to(snapshot.parent))
        record = files.get(relative)
        expected = record.get("sha256") if isinstance(record, dict) else record
        if not isinstance(expected, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", expected):
            raise ValueError(f"Snapshot lacks a valid SHA-256 for {relative}")
        if expected.lower() != actual:
            raise ValueError(f"Dataset chunk differs from pinned snapshot manifest: {relative}")
    return "snapshot_file_hashes"


def read_jsonl(path: Path | str) -> list[dict]:
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_manifest(bundle: Path | str) -> dict:
    """Load a bundle, refusing missing, changed or escaping artifact paths."""
    bundle = Path(bundle).resolve()
    manifest = json.loads((bundle / "manifest.json").read_text())
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported LoRA bundle schema")
    if not manifest.get("files"):
        raise ValueError("Bundle has no file hashes")
    for name, expected in manifest["files"].items():
        path = (bundle / name).resolve()
        if not path.is_relative_to(bundle) or not path.is_file() or hash_file(path) != expected:
            raise ValueError(f"Bundle artifact missing or changed: {name}")
    return manifest


def _seed(seed: int, *parts: str) -> int:
    return int(hashlib.sha256(json.dumps([seed, *parts]).encode()).hexdigest()[:16], 16)


def _pid(value) -> str:
    value = str(value)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError(f"Unsafe participant identifier: {value!r}")
    return value


def questions(value) -> list[tuple[dict, str]]:
    """Read dataset block lists (including its occasional ``data`` wrapper).

    Return each question with preceding descriptive text from its own block.
    We do not recurse into questions, which could expose nested answer fields.
    """
    if isinstance(value, str):
        value = json.loads(value)
    result = []

    def walk(node):
        if isinstance(node, list):
            for child in node:
                walk(child)
        elif isinstance(node, dict):
            if "Questions" in node:
                context = []
                for q in node["Questions"]:
                    if not isinstance(q, dict):
                        raise ValueError("Non-object question")
                    if q.get("QuestionType") == "DB" or q.get("is_descriptive"):
                        if q.get("QuestionText"):
                            context.append(str(q["QuestionText"]))
                    result.append((q, "\n".join(context)))
            elif "data" in node:
                walk(node["data"])
            else:
                raise ValueError("Expected a question block or data wrapper")
        else:
            raise ValueError("Expected JSON block list")

    walk(value)
    if not result:
        raise ValueError("No questions in JSON column")
    return result


def _number(value) -> str:
    if isinstance(value, bool) or value is None or isinstance(value, (dict, list)):
        raise ValueError("missing_or_invalid_numeric_answer")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("missing_or_invalid_numeric_answer") from None
    if not math.isfinite(number):
        raise ValueError("missing_or_invalid_numeric_answer")
    return str(int(number)) if number.is_integer() else str(number)


def _option(position, options: list) -> str:
    number = _number(position)
    if "." in number or not 1 <= int(number) <= len(options):
        raise ValueError("invalid_option_position")
    return str(options[int(number) - 1])


def answer_text(q: dict) -> str:
    """Serialize supported answers to v6's response contract; never guess."""
    a = q.get("Answers")
    if not isinstance(a, dict) or not a:
        raise ValueError("missing_answer")
    typ = q.get("QuestionType")
    settings = q.get("Settings") or {}
    if typ == "MC":
        if settings.get("Selector") in ("MAVR", "MAHR"):
            raise ValueError("unsupported_multiselect")
        options = q.get("Options") or []
        if not options:
            raise ValueError("missing_options")
        position = a.get("SelectedByPosition")
        label = a.get("SelectedText")
        if position is not None:
            result = _option(position, options)
            if label not in (None, "") and label != result:
                raise ValueError("inconsistent_option_label")
            return result
        if isinstance(label, str) and options.count(label) == 1:
            return label
        raise ValueError("missing_option_selection")
    if typ == "Matrix":
        rows, columns = q.get("Rows") or [], q.get("Columns") or []
        values = a.get("SelectedByPosition")
        if not rows or not columns or not isinstance(values, list) or len(values) != len(rows):
            raise ValueError("incomplete_matrix_answer")
        labels = [_option(v, columns) for v in values]
        selected_text = a.get("SelectedText")
        if selected_text is not None and selected_text != labels:
            raise ValueError("inconsistent_matrix_labels")
        return "\n".join(f"{i}. {label}" for i, label in enumerate(labels, 1))
    if typ == "Slider":
        values = a.get("Values")
        count = max(1, len(q.get("Statements") or []))
        if not isinstance(values, list) or len(values) != count:
            raise ValueError("incomplete_slider_answer")
        numbers = [_number(v) for v in values]
        bounds = q.get("Range") or {}
        for value in numbers:
            if bounds.get("Min") is not None and float(value) < float(bounds["Min"]):
                raise ValueError("out_of_range_slider")
            if bounds.get("Max") is not None and float(value) > float(bounds["Max"]):
                raise ValueError("out_of_range_slider")
        return "\n".join(numbers)
    if typ == "TE":
        if settings.get("Selector") == "FORM":
            raise ValueError("unsupported_text_form")
        value = a.get("Text")
        if settings.get("ContentType") == "ValidNumber":
            return _number(value)
        if not isinstance(value, (str, int, float)) or isinstance(value, bool) or not str(value).strip():
            raise ValueError("missing_text_answer")
        return str(value).strip()
    raise ValueError(f"unsupported_type_{typ}")


def participant_splits(pids: list[str], seed: int, validation_fraction: float, test_fraction: float) -> dict:
    if not (0 < validation_fraction < 1 and 0 < test_fraction < 1 and validation_fraction + test_fraction < 1):
        raise ValueError("Split fractions must be positive and leave a training set")
    ordered = sorted(pids)
    if len(set(ordered)) != len(ordered) or len(ordered) < 3:
        raise ValueError("Need at least three unique participants")
    random.Random(seed).shuffle(ordered)
    nv, nt = max(1, int(len(ordered) * validation_fraction)), max(1, int(len(ordered) * test_fraction))
    if nv + nt >= len(ordered):
        raise ValueError("Split leaves no training participants")
    return {"validation": sorted(ordered[:nv]), "test": sorted(ordered[nv:nv + nt]),
            "train": sorted(ordered[nv + nt:])}


def profile_for(entries: list[dict], pid: str, seed: int, max_questions: int, max_chars: int,
                exclude_qid: str | None = None) -> tuple[str, list[str]]:
    """Deterministic bounded context; remove every occurrence of target QID."""
    candidates = [e for e in entries if e["qid"] != exclude_qid]
    random.Random(_seed(seed, pid, "profile")).shuffle(candidates)
    pieces, qids, used = [], [], 0
    for e in candidates:
        piece = f"{prompts_v6.question_to_text(e['question'], e['context'])}\nRecorded answer: {e['answer']}"
        if used + len(piece) + 2 > max_chars:
            continue
        pieces.append(piece)
        qids.append(e["qid"])
        used += len(piece) + 2
        if len(pieces) >= max_questions:
            break
    return "\n\n".join(pieces), qids


def _example(pid: str, entry: dict, profile: str = "", context_qids: list | None = None) -> dict:
    system, user = prompts_v6.render(profile, entry["question"], entry["context"])
    return {"pid": pid, "qid": entry["qid"], "context_qids": context_qids or [],
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user},
                         {"role": "assistant", "content": entry["answer"]}]}


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_rows(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    if count == 0:
        raise ValueError(f"No eligible examples for {path}")
    return count


def prepare(rows: list[dict], out: Path | str, *, seed: int = 42, validation_fraction: float = .1,
            test_fraction: float = .1, personal_validation_fraction: float = .2,
            limit_test_participants: int | None = None, max_context_questions: int = 8,
            max_context_chars: int = 6000, max_shared_train_examples: int | None = None,
            max_shared_validation_examples: int | None = None, source_hashes: dict | None = None,
            source_revision_verified: bool = False,
            source_revision_evidence: str = "not_supplied", personal_pids: list[str] | None = None,
            cohort_role: str = "evaluation", personal_only_evaluation: bool = False) -> dict:
    """Build from in-memory dataset records (also supports fixture-based tests)."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite bundle: {out}")
    if cohort_role not in ("development", "evaluation"):
        raise ValueError("Cohort role must be development or evaluation")
    if cohort_role == "development" and personal_pids is None:
        raise ValueError("Development bundles require explicit personal participant IDs")
    if personal_only_evaluation and (cohort_role != "evaluation" or personal_pids is None):
        raise ValueError("Personal-only evaluation requires an explicit evaluation cohort")
    if personal_pids is not None and limit_test_participants is not None:
        raise ValueError("Explicit personal participant IDs cannot be combined with a test participant cap")
    if max_context_questions < 1 or max_context_chars < 1 or not 0 < personal_validation_fraction < 1:
        raise ValueError("Invalid context budget or personal validation fraction")
    for cap in (limit_test_participants, max_shared_train_examples, max_shared_validation_examples):
        if cap is not None and cap < 1:
            raise ValueError("Pilot caps must be positive")
    people = {_pid(row["pid"]): row for row in rows}
    if len(people) != len(rows):
        raise ValueError("Duplicate participants")
    splits = participant_splits(list(people), seed, validation_fraction, test_fraction)
    if personal_pids is not None:
        if not isinstance(personal_pids, list) or not personal_pids:
            raise ValueError("Personal participant IDs must be a nonempty JSON list")
        eval_pids = [_pid(pid) for pid in personal_pids]
        if len(eval_pids) != len(set(eval_pids)):
            raise ValueError("Personal participant IDs must be unique")
        unknown = set(eval_pids) - set(people)
        if unknown:
            raise ValueError(f"Unknown personal participant IDs: {sorted(unknown)}")
        if (cohort_role == "evaluation" and not personal_only_evaluation
                and not set(eval_pids) <= set(splits["test"])):
            raise ValueError("Evaluation participant IDs must belong to the fixed test split")
        eval_pids.sort()
    else:
        eval_pids = list(splits["test"])
        random.Random(_seed(seed, "evaluation_pilot")).shuffle(eval_pids)
        if limit_test_participants:
            eval_pids = eval_pids[:limit_test_participants]
        eval_pids.sort()
    excluded = set()
    for row in people.values():
        for name in ("wave4_Q_wave1_3_A", "wave4_Q_wave4_A"):
            for q, _ in questions(row[name]):
                if q.get("QuestionID"):
                    excluded.add(str(q["QuestionID"]))
    if not excluded:
        raise ValueError("No held-out QuestionIDs; cannot establish leakage boundary")
    entries, skipped = {}, Counter()
    for pid, row in people.items():
        entries[pid] = []
        for q, context in questions(row["wave1_3_persona_json"]):
            qid = str(q.get("QuestionID") or "")
            if qid in excluded:
                raise ValueError(f"Held-out question {qid} appears in persona training source for {pid}")
            if q.get("QuestionType") == "DB" or q.get("is_descriptive"):
                continue
            if not qid:
                raise ValueError(f"Question without QuestionID for {pid}")
            try:
                answer = answer_text(q)
            except ValueError as error:
                skipped[str(error)] += 1
                continue
            entries[pid].append({"qid": qid, "question": prompts_v6.remove_answers(q),
                                 "context": context, "answer": answer})
    personal_splits = {}
    for pid in eval_pids:
        groups = sorted({e["qid"] for e in entries[pid]})
        if len(groups) < 2:
            raise ValueError(f"Participant {pid} has fewer than two eligible question groups")
        random.Random(_seed(seed, pid, "personal_split")).shuffle(groups)
        n = max(1, int(len(groups) * personal_validation_fraction))
        personal_splits[pid] = {"validation": sorted(groups[:n]), "train": sorted(groups[n:])}
    if not personal_only_evaluation and any(not entries[pid] for key in ("train", "validation") for pid in splits[key]):
        raise ValueError("A shared participant has no eligible training questions")
    out.mkdir(parents=True)
    counts = {}
    for split, cap in (("train", max_shared_train_examples), ("validation", max_shared_validation_examples)):
        if personal_only_evaluation:
            continue
        candidates = [(pid, index) for pid in splits[split] for index in range(len(entries[pid]))]
        random.Random(_seed(seed, "shared", split)).shuffle(candidates)
        if cap:
            candidates = candidates[:cap]

        def examples():
            for pid, index in candidates:
                entry = entries[pid][index]
                profile, qids = profile_for(entries[pid], pid, seed, max_context_questions,
                                           max_context_chars, entry["qid"])
                if not profile:
                    raise ValueError(f"Context budget produces an empty shared profile for {pid}/{entry['qid']}")
                yield _example(pid, entry, profile, qids)

        name = f"shared/{split}.jsonl"
        counts[name] = _write_rows(out / name, examples())
    for pid, groups in personal_splits.items():
        for split in ("train", "validation"):
            allowed = set(groups[split])
            name = f"personal/{pid}/{split}.jsonl"
            counts[name] = _write_rows(out / name, (_example(pid, e) for e in entries[pid] if e["qid"] in allowed))
    if cohort_role == "evaluation":
        profiles = {pid: profile_for(entries[pid], pid, seed, max_context_questions, max_context_chars)
                    for pid in eval_pids}
        if any(not text for text, _ in profiles.values()):
            raise ValueError("Context budget produces an empty evaluation profile")
        _write_json(out / "eval/pids.json", eval_pids)
        _write_json(out / "eval/personas.json", {pid: text for pid, (text, _) in profiles.items()})
        _write_json(out / "eval/profile_qids.json", {pid: qids for pid, (_, qids) in profiles.items()})
    manifest = {
        "schema_version": SCHEMA_VERSION, "dataset_revision": DATASET_REVISION, "seed": seed,
        "source_revision_verified": source_revision_verified,
        "source_revision_evidence": source_revision_evidence,
        "source_sha256": source_hashes or {}, "splits": splits, "evaluation_pids": eval_pids,
        "personal_question_splits": personal_splits, "excluded_evaluation_qids": sorted(excluded),
        "counts": counts, "skipped_training_questions": dict(sorted(skipped.items())),
        "context_policy": {"max_questions": max_context_questions, "max_chars": max_context_chars,
                           "selection": "seeded per participant; all target-QID occurrences excluded"},
        "pilot_caps": {"test_participants": limit_test_participants, "shared_train": max_shared_train_examples,
                       "shared_validation": max_shared_validation_examples},
        "deviations": [
            "LoRA supervised training on supported non-evaluation Waves 1–3 persona questions only.",
            "Shared adapter has disjoint train/validation/test participants; personal adapters use own test-person support data.",
            "Shared/profile context is a seeded bounded selection, not the historical full-text persona baseline.",
            "Multi-select and text-form targets, incomplete and inconsistent answers are excluded with counts.",
            "Personal validation holds out whole QuestionIDs, including reused IDs; no persona context is supplied.",
            "Pilot evaluation is a subset of the globally held-out participants; historical full-cohort scores are not paired controls.",
        ],
        "files": {str(p.relative_to(out)): hash_file(p) for p in sorted(out.rglob("*")) if p.is_file()},
    }
    # Preserve the original default manifest byte-for-byte. Explicit cohorts
    # carry their role and canonical selection identity; the legacy key
    # evaluation_pids also supplies personal training targets to lora_train.
    if personal_pids is not None:
        manifest["cohort_role"] = cohort_role
        manifest["participant_selection"] = {
            "method": "explicit_personal_pids",
            "pids_sha256": hashlib.sha256(json.dumps(eval_pids).encode()).hexdigest(),
            "global_participant_splits_unchanged": True,
        }
    if cohort_role == "development":
        manifest["deviations"] = [
            item for item in manifest["deviations"]
            if not item.startswith("Shared adapter has") and not item.startswith("Pilot evaluation is")
        ] + [
            "Development-only personal cohort; evaluation_pids registers training targets, not a final benchmark cohort.",
            "Global shared participant splits are unchanged; explicit development participants may belong to any split.",
            "Benchmark evaluation is disabled and no evaluation artifacts are generated for this bundle.",
        ]
    if personal_only_evaluation:
        manifest["allowed_conditions"] = ["empty", "personal", "shuffled"]
        manifest["participant_selection"]["method"] = "registered_personal_only_evaluation"
        manifest["participant_selection"]["outside_original_test_split"] = sorted(set(eval_pids) - set(splits["test"]))
        manifest["deviations"] = [
            item for item in manifest["deviations"]
            if not item.startswith("Shared adapter has") and not item.startswith("Pilot evaluation is")
        ] + [
            "New explicit personal-only evaluation cohort; original participant splits are retained as historical metadata.",
            "No shared training artifacts are produced; only empty, personal and shuffled conditions are permitted.",
            "Personal adapters use each evaluation participant's permitted support answers; benchmark questions remain globally excluded.",
        ]
    _write_json(out / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--wave-dir", type=Path, default=Path("data/raw/wave_split/chunks"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=.1)
    parser.add_argument("--test-fraction", type=float, default=.1)
    parser.add_argument("--personal-validation-fraction", type=float, default=.2)
    parser.add_argument("--limit-test-participants", type=int)
    parser.add_argument("--personal-pids-file", type=Path,
                        help="JSON list of explicit personal participant IDs; required for development bundles")
    parser.add_argument("--cohort-role", choices=("development", "evaluation"), default="evaluation")
    parser.add_argument("--personal-only-evaluation", action="store_true",
                        help="Use a newly registered explicit evaluation cohort; disables shared/profile conditions")
    parser.add_argument("--max-context-questions", type=int, default=8)
    parser.add_argument("--max-context-chars", type=int, default=6000)
    parser.add_argument("--max-shared-train-examples", type=int)
    parser.add_argument("--max-shared-validation-examples", type=int)
    args = parser.parse_args()
    if args.cohort_role == "development" and args.personal_pids_file is None:
        parser.error("--cohort-role development requires --personal-pids-file")
    if args.personal_pids_file is not None and args.limit_test_participants is not None:
        parser.error("--personal-pids-file cannot be combined with --limit-test-participants")
    personal_pids = None
    if args.personal_pids_file is not None:
        try:
            personal_pids = json.loads(args.personal_pids_file.read_text())
        except (OSError, ValueError) as exc:
            parser.error(f"Cannot read personal participant ID list: {exc}")
        if not isinstance(personal_pids, list) or not personal_pids:
            parser.error("--personal-pids-file must contain a nonempty JSON list")
    if args.out.exists():
        parser.error(f"Refusing to overwrite bundle: {args.out}")
    files = sorted(args.wave_dir.glob("*.parquet"))
    if not files:
        parser.error(f"No parquet chunks under {args.wave_dir}")
    source_hashes = {str(p.resolve()): hash_file(p) for p in files}
    try:
        evidence = verify_snapshot(args.wave_dir, source_hashes)
    except ValueError as exc:
        parser.error(str(exc))
    import pyarrow.parquet as pq
    columns = ["pid", "wave1_3_persona_json", "wave4_Q_wave1_3_A", "wave4_Q_wave4_A"]
    rows = [row for path in files for row in pq.read_table(path, columns=columns).to_pylist()]
    options = vars(args).copy()
    options.pop("wave_dir")
    options.pop("personal_pids_file")
    options["personal_pids"] = personal_pids
    manifest = prepare(rows, source_hashes=source_hashes,
                       source_revision_verified=evidence == "snapshot_file_hashes",
                       source_revision_evidence=evidence, **options)
    print(json.dumps({"bundle": str(args.out), "evaluation_pids": manifest["evaluation_pids"],
                      "counts": manifest["counts"], "skipped_training_questions": manifest["skipped_training_questions"]}, indent=2))


if __name__ == "__main__":
    main()

"""Leakage boundaries and exact answer serialization for LoRA preparation."""
import json

import pytest

from src import lora_data as data


def mc(qid, answer="Yes", position=1):
    return {"QuestionID": qid, "QuestionType": "MC", "QuestionText": f"Question {qid}?",
            "Options": ["Yes", "No"], "Settings": {"Selector": "SAVR"},
            "Answers": {"SelectedText": answer, "SelectedByPosition": position}}


def fixture_rows():
    rows = []
    for pid in range(20):
        q = [mc(f"Q{i}") for i in range(10)]
        rows.append({"pid": str(pid), "wave1_3_persona_json": [{"Questions": q}],
                     "wave4_Q_wave1_3_A": [{"Questions": [mc("EVAL", "No", 2)]}],
                     "wave4_Q_wave4_A": [{"Questions": [mc("EVAL")]}]})
    return rows


def test_participant_and_question_leakage_boundaries(tmp_path):
    out = tmp_path / "bundle"
    manifest = data.prepare(fixture_rows(), out, limit_test_participants=2)
    splits = {k: set(v) for k, v in manifest["splits"].items()}
    assert not splits["train"] & splits["validation"]
    assert not splits["train"] & splits["test"]
    assert not splits["validation"] & splits["test"]
    for split in ("train", "validation"):
        rows = data.read_jsonl(out / "shared" / f"{split}.jsonl")
        assert {r["pid"] for r in rows} == splits[split]
        assert all(r["qid"] not in r["context_qids"] for r in rows)
        assert all("EVAL" not in json.dumps(r) for r in rows)
    for pid in manifest["evaluation_pids"]:
        train = data.read_jsonl(out / "personal" / pid / "train.jsonl")
        val = data.read_jsonl(out / "personal" / pid / "validation.jsonl")
        assert not {r["qid"] for r in train} & {r["qid"] for r in val}
        assert all(r["messages"][1]["content"].startswith("Persona Profile:\n\n\n") for r in train + val)
    assert data.load_manifest(out) == manifest


def test_collision_fails_before_writing(tmp_path):
    rows = fixture_rows()
    rows[0]["wave1_3_persona_json"][0]["Questions"].append(mc("EVAL"))
    with pytest.raises(ValueError, match="Held-out question"):
        data.prepare(rows, tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()


def test_pilot_caps_do_not_change_global_splits(tmp_path):
    a = data.prepare(fixture_rows(), tmp_path / "a", limit_test_participants=1,
                     max_shared_train_examples=7, max_shared_validation_examples=3)
    b = data.prepare(list(reversed(fixture_rows())), tmp_path / "b", limit_test_participants=2)
    assert a["splits"] == b["splits"]
    assert set(a["evaluation_pids"]) <= set(b["evaluation_pids"])
    assert a["counts"]["shared/train.jsonl"] == 7
    assert a["counts"]["shared/validation.jsonl"] == 3


def test_bundle_is_immutable_and_detects_changed_data(tmp_path):
    out = tmp_path / "bundle"
    data.prepare(fixture_rows(), out)
    with pytest.raises(FileExistsError):
        data.prepare(fixture_rows(), out)
    (out / "shared/train.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="artifact missing or changed"):
        data.load_manifest(out)


def test_matrix_and_slider_preserve_row_order_and_zero():
    matrix = {"QuestionType": "Matrix", "Rows": ["A", "B"], "RowsID": ["1", "10"],
              "Columns": ["Never", "Always"], "Answers": {"SelectedByPosition": [2, 1]}}
    assert data.answer_text(matrix) == "1. Always\n2. Never"
    slider = {"QuestionType": "Slider", "Statements": ["A", "B"], "Range": {"Min": 0, "Max": 100},
              "Answers": {"Values": [0, 2.5]}}
    assert data.answer_text(slider) == "0\n2.5"
    assert data.answer_text({"QuestionType": "TE", "Settings": {"ContentType": "ValidNumber"},
                             "Answers": {"Text": "0"}}) == "0"


@pytest.mark.parametrize("q", [
    {"QuestionType": "Matrix", "Rows": ["A", "B"], "Columns": ["Y", "N"], "Answers": {"SelectedByPosition": [1]}},
    {"QuestionType": "Slider", "Statements": ["A"], "Answers": {"Values": [None]}},
    {"QuestionType": "TE", "Settings": {"ContentType": "ValidNumber"}, "Answers": {"Text": "NaN"}},
    {"QuestionType": "TE", "Settings": {"Selector": "FORM"}, "Answers": {"Text": [{"A": "x"}]}},
    {"QuestionType": "MC", "Settings": {"Selector": "MAVR"}, "Options": ["A", "B"], "Answers": {"SelectedByPosition": [1, 2]}},
    mc("Q", "No", 1),
])
def test_invalid_or_unsupported_answers_never_become_labels(q):
    with pytest.raises(ValueError):
        data.answer_text(q)


def test_reused_qid_excluded_from_context_and_kept_in_same_split(tmp_path):
    rows = fixture_rows()
    for row in rows:
        row["wave1_3_persona_json"][0]["Questions"].append(mc("Q0", "No", 2))
    out = tmp_path / "bundle"
    manifest = data.prepare(rows, out)
    for r in data.read_jsonl(out / "shared/train.jsonl"):
        assert r["qid"] not in r["context_qids"]
    for pid in manifest["evaluation_pids"]:
        tr = data.read_jsonl(out / "personal" / pid / "train.jsonl")
        va = data.read_jsonl(out / "personal" / pid / "validation.jsonl")
        assert sum(r["qid"] == "Q0" for r in tr) in (0, 2)
        assert sum(r["qid"] == "Q0" for r in va) in (0, 2)


def test_raw_text_and_retest_answers_do_not_enter_training(tmp_path):
    rows = fixture_rows()
    for row in rows:
        row["wave1_3_persona_text"] = "UNTRUSTED PROFILE TEXT"
        row["persona_text"] = "LEAKY WAVE FOUR PROFILE"
        row["wave4_Q_wave4_A"][0]["Questions"][0]["Answers"]["SelectedText"] = "HELDOUT_SECRET"
    out = tmp_path / "bundle"
    data.prepare(rows, out)
    combined = "\n".join(p.read_text() for p in out.rglob("*.jsonl"))
    assert "HELDOUT_SECRET" not in combined
    assert "UNTRUSTED PROFILE TEXT" not in combined
    assert "LEAKY WAVE FOUR PROFILE" not in combined


def test_deterministic_bundle_artifacts(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    ma = data.prepare(fixture_rows(), a)
    mb = data.prepare(fixture_rows(), b)
    assert ma == mb


def test_data_wrapper_and_descriptive_context():
    result = data.questions({"data": {"Questions": [
        {"QuestionType": "DB", "QuestionText": "Imagine a coin toss."}, mc("Q")
    ]}})
    assert result[-1][1] == "Imagine a coin toss."


def test_manifest_cannot_reference_files_outside_bundle(tmp_path):
    out = tmp_path / "bundle"
    manifest = data.prepare(fixture_rows(), out)
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    manifest["files"]["../outside.json"] = data.hash_file(outside)
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="artifact missing or changed"):
        data.load_manifest(out)


def test_snapshot_metadata_is_not_claimed_as_content_verification(tmp_path):
    wave_dir = tmp_path / "wave_split/chunks"
    wave_dir.mkdir(parents=True)
    chunk = wave_dir / "chunk.parquet"
    chunk.write_bytes(b"fixture")
    hashes = {str(chunk): data.hash_file(chunk)}
    assert data.verify_snapshot(wave_dir, hashes) == "no_snapshot_manifest"
    metadata = {"repo_id": "LLM-Digital-Twin/Twin-2K-500", "revision": data.DATASET_REVISION}
    snapshot = tmp_path / "download_manifest.json"
    snapshot.write_text(json.dumps(metadata))
    assert data.verify_snapshot(wave_dir, hashes) == "snapshot_metadata_only"
    metadata["revision"] = "wrong"
    snapshot.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="not the pinned"):
        data.verify_snapshot(wave_dir, hashes)


@pytest.mark.parametrize("object_entry", [False, True])
def test_snapshot_declared_hashes_must_cover_and_match_every_chunk(tmp_path, object_entry):
    wave_dir = tmp_path / "wave_split/chunks"
    wave_dir.mkdir(parents=True)
    chunk = wave_dir / "chunk.parquet"
    chunk.write_bytes(b"fixture")
    sha = data.hash_file(chunk)
    record = {"size": len(b"fixture"), "sha256": sha} if object_entry else sha
    metadata = {"repo_id": "LLM-Digital-Twin/Twin-2K-500", "revision": data.DATASET_REVISION,
                "files": {"wave_split/chunks/chunk.parquet": record}}
    snapshot = tmp_path / "download_manifest.json"
    snapshot.write_text(json.dumps(metadata))
    assert data.verify_snapshot(wave_dir, {str(chunk): sha}) == "snapshot_file_hashes"
    with pytest.raises(ValueError, match="differs from pinned"):
        data.verify_snapshot(wave_dir, {str(chunk): "0" * 64})
    metadata["files"] = {}
    snapshot.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="lacks a valid SHA-256"):
        data.verify_snapshot(wave_dir, {str(chunk): sha})

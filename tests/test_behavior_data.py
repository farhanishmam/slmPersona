"""Leakage boundaries and immutable participant splits for scratch prediction."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from src import behavior_data as data


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def dataset_root(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    root = tmp_path / "repository"
    chunks = root / data.CHUNK_DIR
    chunks.mkdir(parents=True)
    # Deliberately invalid JSON: make_split must never decode response columns.
    table = pa.table({
        "pid": list(range(2058)),
        data.SUPPORT_COLUMN: ["NOT SUPPORT JSON"] * 2058,
        data.TARGET_COLUMN: ["SEALED TARGET JSON"] * 2058,
        "wave4_Q_wave4_A": ["RETEST MUST NEVER BE SELECTED"] * 2058,
    })
    pq.write_table(table, chunks / "wave_persona_chunk_001.parquet")
    paper = [str(i) for i in range(200)]
    tuning = [str(i) for i in range(194, 278)]
    final = [str(i) for i in range(278, 478)]
    excluded = set(paper) | set(tuning)
    cohort = {"paper_development_pids": paper, "prior_lora_tuning_pids": tuning,
              "evaluation_pids": final, "dataset_revision": data.DATASET_REVISION,
              "excluded_pids": sorted(excluded), "eligible_pids": sorted(set(map(str, range(2058))) - excluded)}
    write_json(root / data.INPUT_DIR / "cohort.json", cohort)
    write_json(root / data.INPUT_DIR / "layer_selection_cohort_n200_seed42.json", {"pids": paper})
    write_json(root / data.INPUT_DIR / "development_protocol.json", {"cohort": {"exclude_from_final_lora_evaluation": tuning}})
    write_json(root / "data/raw/download_manifest.json", {"repo_id": "LLM-Digital-Twin/Twin-2K-500", "revision": data.DATASET_REVISION})
    write_json(root / data.MAPPING_PATH, [{"QuestionID": f"heldout-{i}"} for i in range(84)])
    historical = root / "results/old-study/per_person.csv"
    historical.parent.mkdir(parents=True)
    historical.write_text("pid,score\n" + "".join(f"{i},DO_NOT_USE_SCORE\n" for i in range(450, 550)))
    return root


def test_split_is_id_only_disjoint_and_has_within_split_donors(dataset_root, tmp_path, monkeypatch):
    import pyarrow.parquet as pq
    original = pq.read_table
    projections = []

    def record_projection(*args, **kwargs):
        projections.append(kwargs.get("columns"))
        return original(*args, **kwargs)

    monkeypatch.setattr(pq, "read_table", record_projection)
    manifest = data.make_split(dataset_root, tmp_path / "campaign")
    assert projections == [["pid"]]
    assert manifest["counts"] == {"universe": 2058, "excluded": 550, "eligible": 1508, "train": 1108, "validation": 200, "test": 200}
    parts = {key: set(value) for key, value in manifest["splits"].items()}
    assert not parts["train"] & parts["validation"]
    assert not parts["train"] & parts["test"]
    assert not parts["validation"] & parts["test"]
    assert set.union(*parts.values()) == set(map(str, range(550, 2058)))
    for split, donors in manifest["donor_maps"].items():
        assert set(donors) == set(donors.values()) == parts[split]
        assert all(recipient != donor for recipient, donor in donors.items())
    assert manifest["selection_uses_benchmark_outcomes"] is False
    assert len(manifest["excluded_benchmark_qids"]) == 84


def test_frozen_split_is_reproducible_and_refuses_changed_input(dataset_root, tmp_path):
    output = tmp_path / "campaign"
    first = data.make_split(dataset_root, output)
    original_bytes = (output / "split.json").read_bytes()
    assert data.make_split(dataset_root, output) == first
    assert (output / "split.json").read_bytes() == original_bytes
    # Even a changed source outcome cannot silently replace an existing split.
    path = dataset_root / "results/old-study/per_person.csv"
    path.write_text(path.read_text().replace("DO_NOT_USE_SCORE", "CHANGED_SCORE"))
    with pytest.raises(ValueError, match="changed"):
        data.make_split(dataset_root, output)
    assert (output / "split.json").read_bytes() == original_bytes


def test_load_rows_selects_only_requested_people_and_permitted_columns(dataset_root):
    rows = data.load_rows(dataset_root, ["2000", "600"])
    assert [r["pid"] for r in rows] == ["2000", "600"]
    assert all(set(r) == {"pid", data.SUPPORT_COLUMN} for r in rows)
    target_rows = data.load_rows(dataset_root, ["600"], include_targets=True)
    assert set(target_rows[0]) == {"pid", data.SUPPORT_COLUMN, data.TARGET_COLUMN}
    assert "wave4_Q_wave4_A" not in target_rows[0]
    with pytest.raises(ValueError, match="missing"):
        data.load_rows(dataset_root, ["99999"])


def question(qid="support", text="Choose", position=1):
    return {"QuestionID": qid, "QuestionType": "MC", "QuestionText": text,
            "Options": ["a", "b"], "Settings": {"Selector": "SAVR"},
            "Answers": {"SelectedByPosition": position, "SelectedText": ["a", "b"][position - 1]}}


def row(*qs):
    return {"pid": "synthetic", data.SUPPORT_COLUMN: [{"Questions": list(qs)}],
            data.TARGET_COLUMN: "SEALED_AND_UNUSED", "wave4_Q_wave4_A": "NEVER_READ"}


def test_support_excludes_targets_and_distinguishes_reused_qids_without_answer_hashing():
    q1, q2 = question(), question(text="Different question", position=2)
    heldout = question(qid="benchmark")
    features = data.structured_support(row(q1, q2, heldout), {"benchmark"})
    assert len(features) == 2
    assert all(key.startswith("support|MC|") for key in features)
    changed_answer = question(position=2)
    f1 = data.structured_support(row(q1), {"benchmark"})
    f2 = data.structured_support(row(changed_answer), {"benchmark"})
    assert f1.keys() == f2.keys()
    assert list(f1.values()) == ["1"] and list(f2.values()) == ["2"]
    with pytest.raises(ValueError, match="Conflicting"):
        data.structured_support(row(q1, changed_answer), {"benchmark"})


def test_structured_types_and_omitted_free_text_forms_multiselect():
    matrix = {"QuestionID": "m", "QuestionType": "Matrix", "Rows": ["r1", "r2"],
              "Columns": ["no", "yes"], "Answers": {"SelectedByPosition": [1, 2]}}
    slider = {"QuestionID": "s", "QuestionType": "Slider", "Statements": ["s"],
              "Range": {"Min": 0, "Max": 100}, "Answers": {"Values": [25]}}
    numeric = {"QuestionID": "n", "QuestionType": "TE", "Settings": {"ContentType": "ValidNumber"}, "Answers": {"Text": "12.5"}}
    free = {"QuestionID": "f", "QuestionType": "TE", "Answers": {"Text": "free response"}}
    form = copy.deepcopy(numeric); form["QuestionID"] = "form"; form["Settings"]["Selector"] = "FORM"
    multi = question(qid="multi"); multi["Settings"]["Selector"] = "MAVR"
    invalid = copy.deepcopy(slider); invalid["QuestionID"] = "invalid"; invalid["Answers"]["Values"] = [float("nan")]
    features = data.structured_support(row(matrix, slider, numeric, free, form, multi, invalid), {"benchmark"})
    assert len(features) == 4
    assert sorted(value for value in features.values() if isinstance(value, str)) == ["1", "2"]
    assert sorted(value for value in features.values() if isinstance(value, float)) == [12.5, 25.0]
    assert not any(key.startswith(("f|", "form|", "multi|", "invalid|")) for key in features)


def test_encoder_training_only_statistics_unknowns_missingness_and_roundtrip():
    encoder = data.FeatureEncoder.fit([{"cat": "a", "num": 0.0}, {"cat": "b", "num": 2.0}])
    saved = copy.deepcopy(encoder.to_dict())
    # Validation-only keys/categories/outliers must not enter schema or scaling.
    transformed = encoder.transform([{"cat": "new", "num": 100.0, "test_only": "secret"}, {}])
    assert encoder.to_dict() == saved
    assert encoder.n_features == 6  # 2 categories + unknown + missing; value + missing.
    np.testing.assert_array_equal(transformed[0], [0, 0, 1, 0, 5, 0])
    np.testing.assert_array_equal(transformed[1], [0, 0, 0, 1, 0, 1])
    assert saved["features"][1]["median"] == 1.0
    assert saved["features"][1]["std"] == 1.0
    restored = data.FeatureEncoder.from_dict(json.loads(json.dumps(saved)))
    np.testing.assert_array_equal(restored.transform([{}]), encoder.transform([{}]))
    saved["features"][1]["std"] = 0.0
    with pytest.raises(ValueError, match="numeric"):
        data.FeatureEncoder.from_dict(saved)


def test_encoder_refuses_mixed_training_types_and_no_exclusion_boundary():
    with pytest.raises(ValueError, match="Mixed"):
        data.FeatureEncoder.fit([{"x": "category"}, {"x": 1.0}])
    with pytest.raises(ValueError, match="exclusion"):
        data.structured_support(row(question()), set())

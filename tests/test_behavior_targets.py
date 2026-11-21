"""Synthetic boundary and frozen-parser tests for supervised scratch targets."""
import copy
import json
import math

import numpy as np
import pandas as pd
import pytest

from src import behavior_targets as targets, v6_core as core


@pytest.fixture
def example():
    def question(qid, typ, text="Choose", **extra):
        return {"QuestionID": qid, "QuestionType": typ, "QuestionText": text, **extra}

    blocks = [
        {"BlockName": "Pricing", "Questions": [
            question("instruction", "DB", "Imagine buying groceries this week."),
            question("QID9_1", "MC", "Would you purchase butter for $8.45?",
                     Options=["I would purchase", "I would not purchase"],
                     Answers={"SelectedByPosition": 2}),
            question("branch-A", "MC", "Choose the offered product", Options=["Accept", "Decline"],
                     Answers={"SelectedByPosition": 1}),
        ]},
        {"BlockName": "Outcome bias", "Questions": [
            question("ratings", "Matrix", "Rate the outcomes", Rows=["First scenario", "Second scenario"],
                     Columns=["Poor", "Neutral", "Good"], Answers={"SelectedByPosition": [1, 3]}),
        ]},
        {"BlockName": "False consensus", "Questions": [
            question("QID290", "Slider", "Estimate percentages", Statements=["First estimate", "Second estimate"],
                     Range={"Min": 0, "Max": 100}, Answers={"Values": [12.5, 67.25]}),
        ]},
        {"BlockName": "Anchoring", "Questions": [
            question("anchor-check", "MC", "Are there more African countries?", Options=["More", "Fewer"],
                     Answers={"SelectedByPosition": 2}),
            question("anchor", "TE", "How many African countries?", Answers={"Text": "15000"}),
        ]},
        {"BlockName": "Sunk cost", "Questions": [
            question("sunk", "TE", "How many visits?", Answers={"Text": "4.5"}),
        ]},
    ]
    mapping = []
    for qid, columns in [
        ("QID9_1", ["purchase"]), ("branch-A", ["shared_variant_column"]),
        ("branch-B", ["shared_variant_column"]), ("ratings", ["rating_a", "rating_b"]),
        ("QID290", ["estimate_a", "estimate_b"]), ("anchor-check", ["anchor_check"]),
        ("anchor", ["anchor_estimate"]), ("sunk", ["visits"]),
    ]:
        for index, column in enumerate(columns):
            mapping.append({"QuestionID": qid, "catalog_csv_column": column,
                            "formatted_column": f"{qid}_{index}"})
    other = copy.deepcopy(blocks)
    other[0]["Questions"][1]["QuestionText"] = "Would you purchase milk boxes for $25.16?"
    other[0]["Questions"][1]["Answers"] = {"SelectedByPosition": 1}
    other[0]["Questions"][2]["QuestionID"] = "branch-B"
    other[0]["Questions"][2]["Answers"] = {"SelectedByPosition": 2}
    # The other source columns must never enter label or metadata processing.
    rows = [{"pid": "train-a", targets.TARGET_COLUMN: json.dumps({"data": blocks}),
             "wave4_Q_wave4_A": "SEALED RETEST LABELS", "support": "PRIVATE SUPPORT"},
            {"pid": "train-b", targets.TARGET_COLUMN: other,
             "wave4_Q_wave4_A": "ALSO SEALED", "support": "OTHER SUPPORT"}]
    return rows, mapping


def test_conditional_heads_and_equal_task_weights(example):
    rows, mapping = example
    codec = targets.fit_targets(pd.DataFrame(rows), mapping)
    y = codec.transform(rows)
    assert y.shape == (2, 9)
    assert len(codec.tasks) == 5
    assert "anchor-check:anchor_check" not in codec.key_to_index
    a = codec.key_to_index["branch-A:shared_variant_column"]
    b = codec.key_to_index["branch-B:shared_variant_column"]
    assert y[0, a] == 1 and np.isnan(y[0, b])
    assert y[1, b] == 2 and np.isnan(y[1, a])
    assert y[0, codec.key_to_index["anchor:anchor_estimate"]] == 15000
    assert {s["kind"] for s in codec.target_specs} == {"categorical", "bounded", "unbounded"}
    assert codec.target_specs[codec.key_to_index["QID9_1:purchase"]]["score_type"] == "binary"
    assert codec.target_specs[codec.key_to_index["ratings:rating_a"]]["score_type"] == "ordinal"
    assert codec.target_specs[codec.key_to_index["anchor:anchor_estimate"]]["score_type"] == "anchor_decile"
    weights = codec.weights_from_targets(y)
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    for task in codec.tasks:
        indices = [i for i, s in enumerate(codec.target_specs) if s["task"] == task]
        np.testing.assert_allclose(weights[:, indices].sum(axis=1), 1 / 5)
    assert weights[0, b] == weights[1, a] == 0
    np.testing.assert_equal(codec.task_weights(rows), weights)


def test_decoder_round_trips_all_question_types_through_frozen_v6(example):
    rows, mapping = example
    codec = targets.fit_targets(rows, mapping)
    metadata = targets.metadata_rows(rows)
    y = codec.transform(rows)
    outputs = codec.decode(y, metadata)
    core.configure(mapping)
    assert len(outputs) == 14  # Descriptive instruction is not a request.
    for row_index, row in enumerate(metadata):
        outputs_for_person = [r for r in outputs if r["pid"] == row["pid"]]
        assert [r["request_order"] for r in outputs_for_person] == list(range(7))
        for item, output in zip(row["question_metadata"], outputs_for_person):
            assert output["qid"] == item["question"]["QuestionID"]
            assert output["item_id"] == f"v6_{output['request_order']}"
            parsed = core.prediction_to_columns(output["raw_output"], item["question"])
            assert parsed["valid"] is True
            for column, value in parsed["columns"].items():
                key = f"{output['qid']}:{column}"
                expected = y[row_index, codec.key_to_index[key]] if key in codec.key_to_index else 1
                assert value == expected
    slider = next(o for o in outputs if o["qid"] == "QID290")
    assert slider["raw_output"] == "1. 12.5\n2. 67.25"


def test_metadata_only_inference_and_serialized_codec_exclude_answers(example, tmp_path):
    rows, mapping = example
    codec = targets.fit_targets(rows, mapping)
    metadata = targets.metadata_rows(rows)
    assert all(set(r) == {"pid", "question_metadata"} for r in metadata)
    serialized_metadata = json.dumps(metadata)
    serialized_codec = json.dumps(codec.to_dict(), allow_nan=False)
    for forbidden in ("Answers", "SEALED", "PRIVATE SUPPORT", "15000"):
        assert forbidden not in serialized_metadata
        assert forbidden not in serialized_codec
    y = codec.transform(rows)
    for method in (lambda x: codec.decode(y, x), codec.query_features):
        with pytest.raises(ValueError, match="answer-free"):
            method(rows)
        leaked = copy.deepcopy(metadata)
        leaked[0]["question_metadata"][0]["question"]["nested"] = {"Answers": {"Text": "SECRET"}}
        with pytest.raises(ValueError, match="answer-free"):
            method(leaked)
    path = tmp_path / "codec.json"
    codec.save(path)
    restored = targets.TargetCodec.load(path)
    assert restored.to_dict() == codec.to_dict()
    np.testing.assert_equal(restored.transform(rows), y)
    np.testing.assert_array_equal(restored.query_features(metadata), codec.query_features(metadata))
    assert restored.decode(y, metadata) == codec.decode(y, metadata)


def test_query_features_keep_recipient_product_price_context_and_subitem(example):
    rows, mapping = example
    codec = targets.fit_targets(rows, mapping)
    metadata = targets.metadata_rows(rows)
    features = codec.query_features(metadata)
    assert features.shape == (2, 9, 130)
    assert features.dtype == np.float32
    price_head = codec.key_to_index["QID9_1:purchase"]
    assert not np.array_equal(features[0, price_head, :128], features[1, price_head, :128])
    np.testing.assert_allclose(features[:, price_head, 128], [math.log1p(8.45) / 10, math.log1p(25.16) / 10])
    np.testing.assert_array_equal(features[:, price_head, 129], 1)
    branch_a = codec.key_to_index["branch-A:shared_variant_column"]
    assert np.count_nonzero(features[1, branch_a]) == 0
    np.testing.assert_allclose(np.linalg.norm(features[0, :, :128], axis=1)[np.isfinite(codec.transform(rows)[0])], 1, atol=1e-7)
    r1, r2 = (codec.key_to_index[f"ratings:rating_{s}"] for s in ("a", "b"))
    assert not np.array_equal(features[0, r1], features[0, r2])
    changed = copy.deepcopy(metadata)
    changed[0]["question_metadata"][0]["context_text"] = "A completely different context."
    assert not np.array_equal(codec.query_features(changed)[0, price_head], features[0, price_head])


def test_query_and_metadata_fit_are_invariant_to_labels_retest_and_support(example):
    rows, mapping = example
    codec = targets.fit_targets(rows, mapping)
    changed = copy.deepcopy(rows)
    blocks = json.loads(changed[0][targets.TARGET_COLUMN])["data"]
    blocks[0]["Questions"][1]["Answers"] = {"SelectedByPosition": 1}
    blocks[3]["Questions"][1]["Answers"] = {"Text": "-9999"}
    changed[0][targets.TARGET_COLUMN] = blocks
    changed[0]["wave4_Q_wave4_A"] = object()  # Not JSON serializable, never accessed.
    changed[0]["support"] = object()
    other = targets.fit_targets(changed, mapping)
    assert other.to_dict() == codec.to_dict()
    assert targets.metadata_rows(changed) == targets.metadata_rows(rows)
    np.testing.assert_array_equal(other.query_features(targets.metadata_rows(changed)),
                                  codec.query_features(targets.metadata_rows(rows)))
    assert not np.array_equal(other.transform(changed), codec.transform(rows), equal_nan=True)


@pytest.mark.parametrize("key,value,message", [
    ("QID9_1:purchase", 0, "Invalid category"),
    ("QID9_1:purchase", 1.5, "Invalid category"),
    ("ratings:rating_a", 4, "Invalid category"),
    ("QID290:estimate_a", 100.01, "outside legal bounds"),
    ("sunk:visits", -1, "outside legal bounds"),
    ("anchor:anchor_estimate", float("inf"), "Non-finite"),
])
def test_decode_rejects_invalid_predictions(example, key, value, message):
    rows, mapping = example
    codec = targets.fit_targets(rows, mapping)
    y = codec.transform(rows)
    y[0, codec.key_to_index[key]] = value
    with pytest.raises(ValueError, match=message):
        codec.decode(y, targets.metadata_rows(rows))


def test_fit_rejects_invalid_labels_mapping_and_changed_schema(example):
    rows, mapping = example
    bad = copy.deepcopy(rows)
    bad[1][targets.TARGET_COLUMN][0]["Questions"][1]["Answers"]["SelectedByPosition"] = 3
    with pytest.raises(ValueError, match="Invalid category"):
        targets.fit_targets(bad, mapping)
    bad = copy.deepcopy(rows)
    bad[1][targets.TARGET_COLUMN][1]["Questions"][0]["Answers"]["SelectedByPosition"] = [1]
    with pytest.raises(ValueError, match="Answers has 1 values"):
        targets.fit_targets(bad, mapping)
    with pytest.raises(ValueError, match="mapping does not match"):
        targets.fit_targets(rows, [m for m in mapping if m["catalog_csv_column"] != "rating_b"])
    bad = copy.deepcopy(rows)
    bad[1][targets.TARGET_COLUMN][0]["Questions"][1]["Options"] = ["Different", "Options"]
    with pytest.raises(ValueError, match="Inconsistent response schema"):
        targets.fit_targets(bad, mapping)
    with pytest.raises(ValueError, match="unique training"):
        targets.fit_targets([rows[0], rows[0]], mapping)


def test_no_task_may_be_silently_omitted_from_weighting(example):
    rows, mapping = example
    codec = targets.fit_targets(rows, mapping)
    y = codec.transform(rows)
    y[0, codec.key_to_index["anchor:anchor_estimate"]] = np.nan
    with pytest.raises(ValueError, match="no observed scored field for task Anchoring"):
        codec.weights_from_targets(y)


def test_inference_refuses_unknown_structures_duplicate_questions_and_bad_codec(example):
    rows, mapping = example
    codec = targets.fit_targets(rows, mapping)
    metadata = targets.metadata_rows(rows)
    y = codec.transform(rows)
    unknown = copy.deepcopy(metadata)
    unknown[0]["question_metadata"][0]["question"]["QuestionID"] = "unseen"
    with pytest.raises(ValueError, match="Unknown or changed"):
        codec.query_features(unknown)
    duplicate = copy.deepcopy(metadata)
    duplicate[0]["question_metadata"].append(duplicate[0]["question_metadata"][0])
    with pytest.raises(ValueError, match="Duplicate benchmark"):
        codec.decode(y, duplicate)
    with pytest.raises(ValueError, match="wrong shape"):
        codec.decode(y[:, :2], metadata)
    malformed = codec.to_dict() | {"schema_version": 0}
    with pytest.raises(ValueError, match="Unsupported"):
        targets.TargetCodec.from_dict(malformed)
    leaked = copy.deepcopy(codec.to_dict())
    leaked["question_schemas"]["QID9_1"]["Answers"] = {"SelectedByPosition": 1}
    with pytest.raises(ValueError, match="must not contain Answers"):
        targets.TargetCodec.from_dict(leaked)


def test_unbounded_numeric_output_never_uses_scientific_notation(example):
    rows, mapping = example
    codec = targets.fit_targets(rows, mapping)
    y = codec.transform(rows)
    y[:, codec.key_to_index["anchor:anchor_estimate"]] = [1.25e-10, 1.25e20]
    outputs = codec.decode(y, targets.metadata_rows(rows))
    raw = [o["raw_output"] for o in outputs if o["qid"] == "anchor"]
    assert raw == ["0.000000000125", "125000000000000000000"]
    assert [core.parse_single_number(r) for r in raw] == [1.25e-10, 1.25e20]

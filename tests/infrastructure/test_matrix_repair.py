"""Regression coverage for the missing matrix statements and targeted reruns."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from src import data, prompts, run

BROKEN_TASKS = {
    "conjunction problem (Linda)", "non-separability of risks and benefits",
    "prob matching vs. max",
}


def test_catalog_row_statements_survive_without_rowsid():
    items = data.build_items()
    catalog = json.loads((data.RAW / "question_catalog_and_human_response_csv/question_catalog.json").read_text())
    affected = items[items.task.isin(BROKEN_TASKS)]
    assert len(affected) == 30
    for r in affected.itertuples():
        q = data._catalog_entry(catalog, r.qid, r.catalog_csv_column)
        expected = q["Rows"][int(r.catalog_csv_column.rsplit("_", 1)[1]) - 1]
        assert r.sub_text == expected
        assert prompts.strip_html(expected) in prompts.question_payload(r)
    assert not items[items.kind.eq("matrix")].sub_text.isna().any()


def test_blank_matrix_statement_is_rejected():
    item = SimpleNamespace(kind="matrix", question_text="Rate each statement",
                           options_json='["No", "Yes"]', sub_text=None, item_id="broken")
    with pytest.raises(ValueError, match="has no row statement"):
        prompts.render_question_block(item)


def test_targeted_worklist_filters_before_limit(tmp_path, monkeypatch):
    pd.DataFrame([
        {"pid": 1, "item_id": "unaffected", "wave1_3": 1.},
        {"pid": 1, "item_id": "changed", "wave1_3": 2.},
        {"pid": 2, "item_id": "changed", "wave1_3": float("nan")},
    ]).to_parquet(tmp_path / "truth.parquet")
    monkeypatch.setattr(run, "PROCESSED", tmp_path)
    assert run.build_worklist([1, 2], 1, {"changed"}) == [(1, "changed")]
    assert run.build_worklist([1], None) == [(1, "unaffected"), (1, "changed")]

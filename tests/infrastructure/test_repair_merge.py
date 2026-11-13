import importlib.util
import json
from pathlib import Path

import pytest

PATH = next(parent for parent in Path(__file__).resolve().parents if (parent / "config.yaml").is_file()) / "scripts/merge_matrix_repair.py"
spec = importlib.util.spec_from_file_location("merge_matrix_repair_test", PATH)
merge_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(merge_mod)


def test_duplicate_responses_are_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(merge_mod, "ROOT", tmp_path)
    d = tmp_path / "runs/duplicate"
    d.mkdir(parents=True)
    row = json.dumps({"pid": 1, "item_id": "Q1"}) + "\n"
    (d / "raw.jsonl").write_text(row * 2)
    with pytest.raises(ValueError, match="Duplicate response"):
        merge_mod.read_rows("duplicate")


def test_incomplete_repair_cannot_create_merged_results(tmp_path, monkeypatch):
    monkeypatch.setattr(merge_mod, "ROOT", tmp_path)
    cfg = {"model": "qwen", "condition": "zero", "max_new_tokens": 64,
           "temperature": 0, "n_pids": 2, "backend": "mock"}
    for name in ("old", "new"):
        d = tmp_path / "runs" / name
        d.mkdir(parents=True)
        (d / "run_config.json").write_text(json.dumps(cfg))
    (tmp_path / "runs/old/raw.jsonl").write_text(
        '\n'.join(json.dumps({"pid": p, "item_id": "changed"}) for p in (1, 2)) + '\n')
    (tmp_path / "runs/new/raw.jsonl").write_text(json.dumps({"pid": 1, "item_id": "changed"}) + '\n')
    (tmp_path / "repair").mkdir()
    (tmp_path / "repair/item_ids.json").write_text('["changed"]')
    with pytest.raises(ValueError, match="Incomplete repair"):
        merge_mod.merge("old", "new")
    assert not (tmp_path / "runs/new_merged122").exists()

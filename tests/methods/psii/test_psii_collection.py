import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


SCRIPTS = next(parent for parent in Path(__file__).resolve().parents if (parent / "config.yaml").is_file()) / "scripts"
spec = importlib.util.spec_from_file_location("psii_collector_test", SCRIPTS / "collect_psii_continuation.py")
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)


def batch(folder, rows):
    blob = json.dumps({"rows": rows, "cost": {"calls": len(rows)}}).encode()
    path = folder / "batches" / f"{rows[0]['pid']}-{hashlib.sha256(blob).hexdigest()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return path


def test_corrupted_remote_batch_is_rejected(tmp_path):
    path = batch(tmp_path, [{"pid": 1, "item_id": "Q1", "raw_output": "2"}])
    path.write_bytes(path.read_bytes().replace(b'"2"', b'"3"'))
    with pytest.raises(ValueError, match="Damaged S3 batch"):
        collector.recovered_rows(tmp_path)


def test_conflicting_responses_cannot_silently_replace_each_other(tmp_path):
    batch(tmp_path, [{"pid": 1, "item_id": "Q1", "raw_output": "2"}])
    batch(tmp_path, [{"pid": 1, "item_id": "Q1", "raw_output": "3"}])
    with pytest.raises(ValueError, match="Conflicting recovered responses"):
        collector.recovered_rows(tmp_path)


def test_completed_aws_job_can_still_contain_only_partial_research_results(tmp_path, monkeypatch):
    job = "test-psii"
    rid = f"qwen3-4b_psii_demographic_{job}"
    repair = tmp_path / "repair"
    repair.mkdir()
    (repair / "psii_plan.json").write_text(json.dumps({
        "job": job, "initial_balance_usd": 27, "training_rate_usd_per_hour": 1.408,
        "models_in_order": ["4B", "8B"], "expected_responses_per_model": 2,
        "durable_s3_uri": "s3://example/durable/test-psii",
    }))
    source = tmp_path / "outputs" / job / "durable" / rid
    row = {"pid": 1, "item_id": "Q1", "raw_output": "2"}
    batch(source, [row])
    (source / "run_config.json").write_text('{}')
    monkeypatch.setattr(collector, "ROOT", tmp_path)
    monkeypatch.setattr(collector, "aws", lambda *args: {
        "TrainingJobStatus": "Completed", "BillableTimeInSeconds": 3600})
    commands = []
    monkeypatch.setattr(collector.subprocess, "run", lambda cmd, **kwargs: commands.append(cmd))
    def no_partial_merge(*args):
        pytest.fail("Partial responses must never be merged into full results")
    monkeypatch.setattr(collector, "merge", no_partial_merge)
    collector.main()
    state = json.loads((repair / "psii_status.json").read_text())
    assert state["campaign_status"] == "stopped_with_saved_partial_data"
    assert [m["status"] for m in state["models"]] == ["partial", "not_started"]
    assert state["remaining_before_other_aws_charges_usd"] == 25.592
    assert json.loads((tmp_path / "runs" / rid / "raw.jsonl").read_text()) == row
    assert not (repair / "psii_comparison.csv").exists()
    assert commands[0][:3] == ["aws", "s3", "sync"]


def test_collection_never_overwrites_different_existing_data(tmp_path):
    path = tmp_path / "raw.jsonl"
    collector.write_once(path, b"original")
    collector.write_once(path, b"original")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        collector.write_once(path, b"different")
    assert path.read_bytes() == b"original"

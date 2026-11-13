import base64
import hashlib
import json

import pytest

from src.durable import DurableResults, should_stop


class S3:
    def __init__(self, fail=False):
        self.objects = []
        self.fail = fail

    def put_object(self, **kw):
        if self.fail:
            raise RuntimeError("upload failed")
        assert kw["ChecksumSHA256"] == base64.b64encode(hashlib.sha256(kw["Body"]).digest()).decode()
        self.objects.append(kw)


def test_no_local_commit_if_remote_upload_fails(tmp_path):
    d = DurableResults(tmp_path, "s3://bucket/repair", client=S3(fail=True))
    with pytest.raises(RuntimeError, match="upload failed"):
        d.save_batch([{"pid": 1, "item_id": "Q1", "raw_output": "2"}], {"calls": 1})
    assert not (tmp_path / "s3_commits.jsonl").exists()


def test_saved_batch_contains_outputs_and_cost_and_is_acknowledged(tmp_path):
    s3 = S3()
    d = DurableResults(tmp_path, "s3://bucket/repair", client=s3)
    rows = [{"pid": 1, "item_id": "Q1", "raw_output": "2"}]
    d.save_batch(rows, {"calls": 1})
    assert json.loads(s3.objects[0]["Body"])["rows"] == rows
    assert json.loads((tmp_path / "s3_commits.jsonl").read_text())["count"] == 1


def test_complete_marker_is_uploaded_after_raw_data(tmp_path):
    s3 = S3()
    (tmp_path / "raw.jsonl").write_text('{"output":"2"}\n')
    (tmp_path / "run_config.json").write_text('{}')
    d = DurableResults(tmp_path, "s3://bucket/repair", client=s3)
    d.save_final({"complete": True})
    assert s3.objects[-1]["Key"].endswith("progress.json")
    assert any(o["Key"].endswith("raw.jsonl") for o in s3.objects[:-1])


def test_stop_leaves_five_minutes_to_upload_before_deadline():
    assert not should_stop(1000, 699)
    assert should_stop(1000, 700)
    assert not should_stop(None, 2000)

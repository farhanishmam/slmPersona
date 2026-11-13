import importlib.util
import json
from pathlib import Path
import subprocess
import sys

SCRIPTS = next(parent for parent in Path(__file__).resolve().parents if (parent / "config.yaml").is_file()) / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("repair_watcher_test", SCRIPTS / "watch_matrix_repair.py")
watch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watch)


def setup(tmp_path, monkeypatch):
    (tmp_path / "repair").mkdir()
    monkeypatch.setattr(watch, "ROOT", tmp_path)
    monkeypatch.setattr(watch, "STATE", tmp_path / "repair/status.json")
    monkeypatch.setattr(watch, "collect", lambda *args: [])


def test_grounding_waits_for_zero_shot(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    calls = []
    def aws(*args):
        calls.append(args)
        return {"TrainingJobStatus": "InProgress", "SecondaryStatus": "Training"}
    monkeypatch.setattr(watch, "aws", aws)
    watch.main(once=True)
    assert len(calls) == 1 and calls[0][-1] == watch.ZERO
    assert json.loads(watch.STATE.read_text())["jobs"][watch.GROUND]["status"] == "Queued"


def test_grounding_submitted_once_only_after_zero_completes(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    (tmp_path / "repair/grounding_job_request.json").write_text(json.dumps({
        "TrainingJobName": watch.GROUND,
        "ResourceConfig": {"InstanceType": "ml.g5.xlarge", "InstanceCount": 1},
        "StoppingCondition": {"MaxRuntimeInSeconds": 43200},
    }))
    calls = []
    submitted = False
    def aws(*args):
        nonlocal submitted
        calls.append(args)
        if args[1] == "create-training-job":
            submitted = True
            return {}
        if args[-1] == watch.ZERO:
            return {"TrainingJobStatus": "Completed", "BillableTimeInSeconds": 100}
        if not submitted:
            raise subprocess.CalledProcessError(254, args, stderr="Requested resource not found.")
        return {"TrainingJobStatus": "InProgress", "SecondaryStatus": "Starting"}
    monkeypatch.setattr(watch, "aws", aws)
    watch.main(once=True)
    watch.main(once=True)
    assert sum(c[1] == "create-training-job" for c in calls) == 1

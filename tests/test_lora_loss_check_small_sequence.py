"""Control-flow and recovery checks for the sequential loss diagnostic (no GPU)."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import signal
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("loss_small_sequence", ROOT / "scripts/lora_loss_check_small_sequence.py")
sequence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sequence)


def test_small_model_targets_and_frozen_dependency_inventory(monkeypatch):
    assert sequence.MODELS == ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B")
    assert sequence.DEFAULT_OUTPUT == "lora-loss-check-06b-17b-20261119"
    monkeypatch.setattr(sequence, "sha", lambda path: "checked")
    assert set(sequence.script_hashes()) == {
        "scripts/lora_loss_check.py", "scripts/lora_loss_check_preflight_v2.py",
        "scripts/lora_loss_check_small_sequence.py", "SOURCE_MANIFEST.json"}


def test_conflicting_processes_include_original_and_small_model_runners(tmp_path):
    names = ("lora_loss_check_sequence.py", "lora_loss_check_small_sequence.py")
    for pid, name in enumerate(names, 100):
        folder = tmp_path / str(pid)
        folder.mkdir()
        (folder / "cmdline").write_bytes(f"python\0-u\0/repo/scripts/{name}\0".encode())
    assert {p["target"] for p in sequence.conflicting_processes(tmp_path, own_pid=999)} == set(names)


def test_small_model_runner_shares_original_gpu_lock(tmp_path):
    original_spec = importlib.util.spec_from_file_location(
        "original_loss_sequence", ROOT / "scripts/lora_loss_check_sequence.py")
    original = importlib.util.module_from_spec(original_spec)
    original_spec.loader.exec_module(original)
    with original.exclusive_locks(tmp_path / "original-campaign", tmp_path):
        with pytest.raises(RuntimeError, match="holds"):
            with sequence.exclusive_locks(tmp_path / "small-campaign", tmp_path):
                pytest.fail("Small and original sequences shared the GPU concurrently")


def identity(model=sequence.MODELS[0], count=7):
    pids = [str(i) for i in range(count)]
    return {"model": model, "pids": pids, "recorded_eval_loss": {p: 1.0 for p in pids}, "version": "frozen"}


def row(pid, marker, diff=0):
    return {"pid": pid, "identity_sha256": marker,
            "recorded_eval_loss": 1.0, "own_full_loss": 1.0 + diff, "integrity_abs_diff": abs(diff),
            "examples": [{"qid": "heldout", "base": 2.0, "own": 1.0 + diff}],
            "strangers": [{"pid": "donor", "losses": [1.5]}]}


def save_rows(output, document, pids, diff=0):
    marker = sequence.loss.lora_train.canonical_hash(document)
    for pid in pids:
        sequence.loss.write_json(output / "people" / f"{pid}.json", row(pid, marker, diff))


@pytest.mark.parametrize("argv,expected", [
    (["/venv/bin/python", "-u", "-m", "src.lora_train", "--model", "Qwen/0.6B"], ("module", "src.lora_train")),
    (["python3.11", "-W", "ignore", "/tmp/lora_a10080_resume.py", "--repo", "/repo"],
     ("script", "lora_a10080_resume.py")),
    (["python", "-c", "print('src.lora_train lora_loss_check.py')"], None),
    (["bash", "-c", "python -m src.lora_final"], None),
    (["python", "-m", "ipykernel_launcher", "-f", "lora_train.py"], ("module", "ipykernel_launcher")),
])
def test_process_detection_parses_only_executable_target(argv, expected):
    assert sequence.python_target(argv) == expected


def test_conflicting_processes_ignore_self_and_python_command_strings(tmp_path):
    commands = {10: ["python", "/repo/scripts/lora_loss_check_small_sequence.py"],
                11: ["python", "-c", "src.lora_final"],
                12: ["python", "-u", "-m", "src.lora_eval"],
                13: ["python3", "/repo/scripts/lora_a10080_resume.py"]}
    for pid, argv in commands.items():
        folder = tmp_path / str(pid)
        folder.mkdir()
        (folder / "cmdline").write_bytes(b"\0".join(s.encode() for s in argv) + b"\0")
    conflicts = sequence.conflicting_processes(tmp_path, own_pid=10)
    assert {p["pid"] for p in conflicts} == {12, 13}


def test_locks_exclude_another_sequence_and_release_after_exception(tmp_path):
    with sequence.exclusive_locks(tmp_path / "campaign", tmp_path):
        with pytest.raises(RuntimeError, match="holds"):
            with sequence.exclusive_locks(tmp_path / "other-campaign", tmp_path):
                pytest.fail("Concurrent GPU sequences were allowed")
    with pytest.raises(ValueError):
        with sequence.exclusive_locks(tmp_path / "campaign", tmp_path):
            raise ValueError("test interrupted runner")
    with sequence.exclusive_locks(tmp_path / "campaign", tmp_path):
        pass


@pytest.mark.parametrize("corruption", ["mismatch", "nan", "forged_diff", "foreign_identity", "bad_base", "bad_stranger"])
def test_gate_checks_every_saved_row_and_recomputes_losses(tmp_path, corruption):
    document = identity()
    save_rows(tmp_path, document, document["pids"])
    path = tmp_path / "people" / "6.json"  # beyond the initial five-person smoke
    record = json.loads(path.read_text())
    if corruption == "mismatch":
        record["examples"][0]["own"] = record["own_full_loss"] = 1.02
        record["integrity_abs_diff"] = .02
    elif corruption == "nan":
        record["integrity_abs_diff"] = math.nan
    elif corruption == "forged_diff":
        record["examples"][0]["own"] = 1.02
    elif corruption == "foreign_identity":
        record["identity_sha256"] = "other"
    elif corruption == "bad_base":
        record["examples"][0]["base"] = math.inf
    else:
        record["strangers"][0]["losses"][0] = math.nan
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        sequence.gate_rows(tmp_path, document, minimum=5)


def test_gate_requires_registered_smoke_prefix_and_full_cohort(tmp_path):
    document = identity()
    save_rows(tmp_path, document, document["pids"][1:])
    with pytest.raises(ValueError, match="Smoke incomplete"):
        sequence.gate_rows(tmp_path, document, minimum=5)
    with pytest.raises(ValueError, match="Full diagnostic incomplete"):
        sequence.gate_rows(tmp_path, document, complete=True)
    save_rows(tmp_path, document, ["0"])
    assert sequence.gate_rows(tmp_path, document, minimum=5, complete=True)["n_checked"] == 7


@pytest.fixture
def fake_sequence(tmp_path, monkeypatch):
    campaign = tmp_path / sequence.loss.STUDY
    campaign.mkdir()
    (campaign / "final_protocol.json").write_text('{"frozen": true}')
    output = tmp_path / "loss-diagnostic"
    args = argparse.Namespace(campaign=campaign, output=output, dry_run=False)
    monkeypatch.setattr(sequence, "script_hashes", lambda: {"source.py": "frozen"})
    monkeypatch.setattr(sequence, "require_idle", lambda: None)
    events, bad_stage = [], {}

    def initialize(campaign, model, destination):
        document = identity(model)
        events.append((model, "identity"))
        sequence.loss.prepare_output(destination, document)
        return document

    monkeypatch.setattr(sequence, "initialize_output", initialize)

    def preflight(campaign, model, **kwargs):
        assert kwargs["check_runtime"]
        events.append((model, "preflight"))
        return {"status": "passed", "runtime_checked": True}

    def invoke(arguments):
        parsed = sequence.loss.parser().parse_args(arguments)
        stage = "dry" if parsed.dry_run else "smoke" if parsed.limit is not None else "full"
        events.append((parsed.model, stage, parsed.limit))
        if parsed.dry_run:
            return
        document = identity(parsed.model)
        saved = sequence.loss.load_people(parsed.output, document)
        todo = [p for p in document["pids"] if p not in saved]
        if parsed.limit is not None:
            todo = todo[:parsed.limit]
        save_rows(parsed.output, document, todo,
                  diff=.02 if bad_stage.get(parsed.model) == stage else 0)
        if parsed.limit is None:
            sequence.loss.write_json(parsed.output / "summary.json", {
                "integrity_gate": {"passed": bad_stage.get(parsed.model) != stage},
                "identity_sha256": sequence.loss.lora_train.canonical_hash(document)})

    return args, events, bad_stage, preflight, invoke


def test_sequence_dry_run_validates_both_models_without_identity_or_model_work(fake_sequence):
    args, events, _, preflight, invoke = fake_sequence
    args.dry_run = True
    sequence.run_sequence(args, preflight_fn=preflight, invoke_fn=invoke)
    assert [e[1] for e in events] == ["preflight", "dry", "preflight", "dry"]
    assert not list(args.output.glob("*/identity.json"))
    assert json.loads((args.output / "sequence_status.json").read_text())["status"] == "dry_run_complete"


def test_sequence_runs_smoke_then_full_for_06b_before_17b_and_resumes_smoke(fake_sequence):
    args, events, _, preflight, invoke = fake_sequence
    # Establish this orchestration's identity using a successful dry run.
    args.dry_run = True
    sequence.run_sequence(args, preflight_fn=preflight, invoke_fn=invoke)
    args.dry_run = False
    document = identity()
    destination = args.output / "Qwen3-0.6B"
    sequence.loss.prepare_output(destination, document)
    save_rows(destination, document, document["pids"][:2])
    events.clear()
    before = (args.campaign / "final_protocol.json").read_bytes()
    sequence.run_sequence(args, preflight_fn=preflight, invoke_fn=invoke)
    assert [e for e in events if e[1] in {"smoke", "full"}] == [
        (sequence.MODELS[0], "smoke", 3), (sequence.MODELS[0], "full", None),
        (sequence.MODELS[1], "smoke", 5), (sequence.MODELS[1], "full", None)]
    assert (args.campaign / "final_protocol.json").read_bytes() == before
    assert json.loads((args.output / "sequence_status.json").read_text())["status"] == "complete"


def test_resume_with_holes_completes_registered_smoke_prefix(fake_sequence):
    args, events, _, preflight, invoke = fake_sequence
    args.dry_run = True
    sequence.run_sequence(args, preflight_fn=preflight, invoke_fn=invoke)
    args.dry_run = False
    document = identity()
    destination = args.output / "Qwen3-0.6B"
    sequence.loss.prepare_output(destination, document)
    save_rows(destination, document, ["1", "3", "5", "6"])
    events.clear()
    sequence.run_sequence(args, preflight_fn=preflight, invoke_fn=invoke)
    assert (sequence.MODELS[0], "smoke", 3) in events
    assert json.loads((destination / "sequence_smoke_gate.json").read_text())["n_checked"] == 7
    assert json.loads((args.output / "sequence_status.json").read_text())["status"] == "complete"


@pytest.mark.parametrize("needs_kill", [False, True])
def test_child_is_stopped_before_notebook_interruption_escapes(monkeypatch, needs_kill):
    class InterruptedOutput:
        def __iter__(self):
            raise KeyboardInterrupt

    class Child:
        stdout = InterruptedOutput()

        def __init__(self):
            self.calls = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.calls.append("context_exit")

        def poll(self):
            return None

        def terminate(self):
            self.calls.append("terminate")

        def kill(self):
            self.calls.append("kill")

        def wait(self, timeout=None):
            self.calls.append(("wait", timeout))
            if needs_kill and timeout == 15:
                raise sequence.subprocess.TimeoutExpired("loss-check", timeout)
            return -15

    child = Child()
    monkeypatch.setattr(sequence.subprocess, "Popen", lambda *a, **k: child)
    with pytest.raises(KeyboardInterrupt):
        sequence.invoke_loss(["--output", "unused"])
    expected = ["terminate", ("wait", 15)]
    if needs_kill:
        expected += ["kill", ("wait", 5)]
    assert child.calls == [*expected, "context_exit"]


def test_sigterm_unwinds_child_cleanup_and_restores_signal_handler(monkeypatch, tmp_path):
    stopped = []
    original_handler = signal.getsignal(signal.SIGTERM)

    class TerminatedOutput:
        def __iter__(self):
            signal.raise_signal(signal.SIGTERM)
            return iter(())

    class Child:
        stdout = TerminatedOutput()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            stopped.append("context_exit")

        def poll(self):
            return None

        def terminate(self):
            stopped.append("terminate")

        def wait(self, timeout=None):
            stopped.append(("wait", timeout))
            return -15

    monkeypatch.setattr(sequence.subprocess, "Popen", lambda *a, **k: Child())
    monkeypatch.setattr(sequence, "run_sequence", lambda args: sequence.invoke_loss([]))
    with pytest.raises(SystemExit) as result:
        sequence.main(["--campaign", str(tmp_path / sequence.loss.STUDY)])
    assert result.value.code == 128 + signal.SIGTERM
    assert stopped == ["terminate", ("wait", 15), "context_exit"]
    assert signal.getsignal(signal.SIGTERM) == original_handler


@pytest.mark.parametrize("stage", ["smoke", "full"])
def test_failed_06b_gate_stops_before_17b_model_calls(fake_sequence, stage):
    args, events, bad_stage, preflight, invoke = fake_sequence
    bad_stage[sequence.MODELS[0]] = stage
    with pytest.raises(ValueError, match="Integrity gate failed"):
        sequence.run_sequence(args, preflight_fn=preflight, invoke_fn=invoke)
    assert not any(e[0] == sequence.MODELS[1] and e[1] in {"smoke", "full"} for e in events)
    if stage == "smoke":
        assert not any(e[1] == "full" for e in events)
    assert json.loads((args.output / "sequence_status.json").read_text())["status"] == "failed"


def test_existing_bad_row_blocks_additional_scoring_on_resume(fake_sequence):
    args, events, _, preflight, invoke = fake_sequence
    args.dry_run = True
    sequence.run_sequence(args, preflight_fn=preflight, invoke_fn=invoke)
    args.dry_run = False
    document = identity()
    destination = args.output / "Qwen3-0.6B"
    sequence.loss.prepare_output(destination, document)
    save_rows(destination, document, document["pids"][:2], diff=.02)
    events.clear()
    with pytest.raises(ValueError, match="Integrity gate failed"):
        sequence.run_sequence(args, preflight_fn=preflight, invoke_fn=invoke)
    assert not any(e[1] in {"smoke", "full"} for e in events)


def test_changed_sequence_source_is_refused_before_preflight(fake_sequence, monkeypatch):
    args, events, _, preflight, invoke = fake_sequence
    args.dry_run = True
    sequence.run_sequence(args, preflight_fn=preflight, invoke_fn=invoke)
    events.clear()
    monkeypatch.setattr(sequence, "script_hashes", lambda: {"source.py": "changed"})
    with pytest.raises(ValueError, match="resume identity changed"):
        sequence.run_sequence(args, preflight_fn=preflight, invoke_fn=invoke)
    assert not events


def test_output_in_campaign_or_unknown_nonempty_folder_is_refused(fake_sequence):
    args, _, _, preflight, invoke = fake_sequence
    args.output = args.campaign / "diagnostic"
    with pytest.raises(ValueError, match="outside the campaign"):
        sequence.run_sequence(args, preflight_fn=preflight, invoke_fn=invoke)
    args.output = args.campaign.parent / "old-output"
    args.output.mkdir()
    (args.output / "unknown.json").write_text("{}")
    with pytest.raises(ValueError, match="nonempty without its identity"):
        sequence.run_sequence(args, preflight_fn=preflight, invoke_fn=invoke)


def test_actual_loss_api_initializes_without_scoring_and_rejects_changed_resume_identity(tmp_path):
    helpers_spec = importlib.util.spec_from_file_location("loss_fixture_helpers", ROOT / "tests/test_lora_loss_check.py")
    helpers = importlib.util.module_from_spec(helpers_spec)
    helpers_spec.loader.exec_module(helpers)
    campaign, model, _ = helpers.fake_campaign(tmp_path, n=12, n_questions=16, held_out=4)
    output = tmp_path / "zero-model-identity"
    before = {p: sequence.sha(p) for p in campaign.rglob("*") if p.is_file()}
    document = sequence.initialize_output(campaign, model, output)
    assert document["model"] == model and len(document["pids"]) == 12
    assert not (output / "people").exists() and not (output / "summary.json").exists()
    assert before == {p: sequence.sha(p) for p in campaign.rglob("*") if p.is_file()}
    document["device"] = "cpu"
    sequence.loss.write_json(output / "identity.json", document)
    with pytest.raises(ValueError, match="Resume rejected"):
        sequence.initialize_output(campaign, model, output)

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.lora_eval import Generator, derangement, guard_output, load_done, summarize
from src import prompts_v6


def test_mock_answers_new_question_not_profile_contract():
    generator = Generator("unused", "unused", "float32", 8192, "mock")
    question = {"QuestionID": "q", "QuestionType": "MC", "QuestionText": "Buy?", "Options": ["Yes", "No"]}
    system, user = prompts_v6.render("Old question: Return exactly one numeric value", question)
    assert generator.generate(system, user, 64) == "Yes"


def test_donors_are_reproducible_bijective_without_self():
    pids = [str(i) for i in range(20)]
    donors = derangement(pids, 42)
    assert donors == derangement(list(reversed(pids)), 42)
    assert set(donors) == set(donors.values()) == set(pids)
    assert all(pid != donor for pid, donor in donors.items())
    with pytest.raises(ValueError):
        derangement(["1"], 42)


def test_resume_rejects_different_data_or_engine(tmp_path):
    output = tmp_path / "run"
    identity = {"data": "hash1", "engine": "a", "adapter": "hash2"}
    guard_output(output, identity)
    guard_output(output, identity, resume=True)
    for key in identity:
        with pytest.raises(ValueError, match="changed"):
            guard_output(output, {**identity, key: "changed"}, resume=True)
    with pytest.raises(ValueError, match="Output exists"):
        guard_output(output, identity)
    assert json.loads((output / "experiment.json").read_text()) == identity


@pytest.mark.parametrize("bad", ["not json", json.dumps({"pid": "1", "request_order": 1, "qid": "q", "raw_output": "2"}),
                                  json.dumps({"pid": "1", "request_order": 0, "qid": "wrong", "raw_output": "2"})])
def test_resume_rejects_corrupt_or_foreign_records(tmp_path, bad):
    raw = tmp_path / "raw.jsonl"
    raw.write_text(bad + "\n")
    with pytest.raises(ValueError, match="Invalid saved record"):
        load_done(raw, {("1", 0): "q"})


def test_resume_rejects_duplicates(tmp_path):
    raw = tmp_path / "raw.jsonl"
    line = json.dumps({"pid": "1", "request_order": 0, "qid": "q", "raw_output": "2"}) + "\n"
    raw.write_text(line)
    assert load_done(raw, {("1", 0): "q"}) == {("1", 0)}
    raw.write_text(line * 2)
    with pytest.raises(ValueError):
        load_done(raw, {("1", 0): "q"})


def test_resume_rejects_changed_stranger_donor(tmp_path):
    raw = tmp_path / "raw.jsonl"
    raw.write_text(json.dumps({"pid": "1", "request_order": 0, "qid": "q", "raw_output": "2",
                               "adapter_donor": "3"}) + "\n")
    with pytest.raises(ValueError, match="donor differs"):
        load_done(raw, {("1", 0): "q"}, {"1": "2"})


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -0.1, 1.1])
def test_summary_rejects_invalid_participant_metric(tmp_path, invalid):
    import pandas as pd
    out = tmp_path / "results/empty/scoring_v6"
    out.mkdir(parents=True)
    pd.DataFrame({"pid": ["a", "b"], "model_accuracy": [invalid, .7], "human_accuracy": [.8, .8]}).to_csv(
        out / "participant_summary.csv", index=False)
    with pytest.raises(ValueError, match="finite"):
        summarize(tmp_path, ["empty"], ["a", "b"])


def test_paired_report_requires_exact_registered_cohort(tmp_path):
    import pandas as pd
    for condition, pids in (("shared", ["a", "b"]), ("profile", ["a", "c"])):
        out = tmp_path / "results" / condition / "scoring_v6"
        out.mkdir(parents=True)
        pd.DataFrame({"pid": pids, "model_accuracy": [.6, .7], "human_accuracy": [.8, .8]}).to_csv(
            out / "participant_summary.csv", index=False)
    with pytest.raises(ValueError, match="coverage"):
        summarize(tmp_path, ["shared", "profile"], ["a", "b"])


@pytest.mark.parametrize("backend", ["mock", "transformers"])
def test_development_bundle_cannot_run_benchmark(tmp_path, backend):
    from src.lora_data import hash_file
    from src.lora_eval import main

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    support = bundle / "support.jsonl"
    support.write_text("{}\n")
    (bundle / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "cohort_role": "development", "evaluation_pids": ["1"],
        "files": {"support.jsonl": hash_file(support)},
    }))
    output = tmp_path / "evaluation"
    # There are no evaluation artifacts or dataset files. The role guard must
    # run before any benchmark loading, adapter loading, generation or writes.
    with pytest.raises(ValueError, match="benchmark evaluation is disabled"):
        main(["--bundle", str(bundle), "--output", str(output), "--revision", "a" * 40,
              "--backend", backend])
    assert not output.exists()


def test_registered_personal_cohort_rejects_shared_conditions_before_generation(tmp_path):
    from src import lora_eval, lora_data
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    support = bundle / "support.jsonl"
    support.write_text("{}\n")
    (bundle / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "cohort_role": "evaluation", "evaluation_pids": ["1"],
        "allowed_conditions": ["empty", "personal", "shuffled"],
        "files": {"support.jsonl": lora_data.hash_file(support)},
    }))
    with pytest.raises(ValueError, match="not permitted"):
        lora_eval.main(["--bundle", str(bundle), "--output", str(tmp_path / "eval"),
                        "--revision", "a" * 40, "--conditions", "shared", "--backend", "mock"])
    assert not (tmp_path / "eval").exists()


def test_budget_resume_preserves_requests_and_completed_evaluation_needs_no_generator(tmp_path, monkeypatch):
    """A real interruption boundary must not regenerate saved recipient/donor requests."""
    from types import SimpleNamespace
    import pandas as pd
    from src import lora_eval, lora_data, lora_train, score_v6

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    personas = bundle / "eval/personas.json"
    personas.parent.mkdir()
    personas.write_text(json.dumps({"a": "", "b": ""}))
    (bundle / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "cohort_role": "evaluation", "evaluation_pids": ["a", "b"],
        "seed": 42, "dataset_revision": lora_data.DATASET_REVISION,
        "allowed_conditions": ["empty", "personal", "shuffled"],
        "files": {"eval/personas.json": lora_data.hash_file(personas)},
    }))
    wave = tmp_path / "wave"
    wave.mkdir()
    (wave / "chunk.parquet").write_text("fixture")
    mapping = tmp_path / "mapping.json"
    mapping.write_text("{}")
    items = [{"question": {"QuestionID": str(i), "QuestionType": "MC", "QuestionText": "Choose",
                            "Options": ["Yes", "No"], "Answers": {"SelectedText": "No"}}} for i in range(2)]
    cohort = SimpleNamespace(people={p: SimpleNamespace(items=items) for p in ("a", "b")})
    monkeypatch.setattr(score_v6, "load_cohort", lambda *a: cohort)
    monkeypatch.setattr(lora_eval.provenance, "collect", lambda *a: {})
    monkeypatch.setattr(lora_eval.provenance, "record_session", lambda *a: None)
    monkeypatch.setattr(lora_train, "environment", lambda: {"fixture": True})
    monkeypatch.setattr(lora_eval, "source_hashes", lambda: {"fixture": "unchanged"})
    state = {"time": 0, "generated": 0, "loaded": 0, "scored": 0}
    monkeypatch.setattr(lora_eval.time, "monotonic", lambda: state["time"])

    class FakeGenerator:
        def __init__(self, *a):
            state["loaded"] += 1

        def select(self, adapter):
            pass

        def generate(self, system, user, max_tokens):
            assert "SelectedText" not in user
            state["time"] += 1
            state["generated"] += 1
            return "Yes"

    monkeypatch.setattr(lora_eval, "Generator", FakeGenerator)

    def score(run_id, runs_dir, results_dir, cohort):
        rows = lora_data.read_jsonl(runs_dir / run_id / "raw.jsonl")
        assert len(rows) == 4 and {r["pid"] for r in rows} == {"a", "b"}
        out = results_dir / run_id / "scoring_v6"
        out.mkdir(parents=True)
        pd.DataFrame({"pid": ["a", "b"], "model_accuracy": [.6, .7], "human_accuracy": [.8, .8]}).to_csv(
            out / "participant_summary.csv", index=False)
        state["scored"] += 1

    monkeypatch.setattr(score_v6, "score_run", score)
    output = tmp_path / "evaluation"
    args = ["--bundle", str(bundle), "--output", str(output), "--revision", "a" * 40,
            "--wave-dir", str(wave), "--mapping", str(mapping), "--backend", "mock",
            "--conditions", "empty", "personal", "shuffled"]
    result = lora_eval.main([*args, "--max-wall-seconds", "2"])
    assert result["status"] == "budget_limit"
    assert state["generated"] == 2 and state["scored"] == 0
    raw = output / "runs/empty/raw.jsonl"
    prefix = raw.read_bytes()
    frozen_identity = (output / "experiment.json").read_bytes()

    lora_eval.main([*args, "--max-wall-seconds", "100", "--resume"])
    assert raw.read_bytes().startswith(prefix)
    assert (output / "experiment.json").read_bytes() == frozen_identity
    assert state["generated"] == 12 and state["scored"] == 3
    assert json.loads((output / "evaluation_status.json").read_text())["status"] == "complete"
    donors = derangement(["a", "b"], 42)
    assert all(r["adapter_donor"] == donors[r["pid"]] for r in lora_data.read_jsonl(output / "runs/shuffled/raw.jsonl"))
    loaded = state["loaded"]
    lora_eval.main([*args, "--max-wall-seconds", "100", "--resume"])
    assert state["generated"] == 12 and state["scored"] == 3 and state["loaded"] == loaded


def test_interrupted_scoring_preserves_attempt_and_can_resume_without_touching_raw(tmp_path, monkeypatch):
    from src import lora_eval, lora_data, score_v6

    run = tmp_path / "runs/empty"
    run.mkdir(parents=True)
    raw = run / "raw.jsonl"
    raw.write_text('{"saved": "generation"}\n')
    raw_sha = lora_data.hash_file(raw)
    calls = []

    def score(condition, runs, results, cohort):
        out = results / condition / "scoring_v6"
        out.mkdir(parents=True)
        calls.append(out)
        (out / "participant_summary.csv").write_text("partial" if len(calls) == 1 else "complete")
        if len(calls) == 1:
            raise InterruptedError("runtime disconnected during scoring")

    monkeypatch.setattr(score_v6, "score_run", score)
    with pytest.raises(InterruptedError):
        lora_eval.score_condition(tmp_path, "empty", object(), raw_sha, "experiment")
    assert not (tmp_path / "results/empty").exists()
    assert not (run / "score_complete.json").exists()
    assert (calls[0] / "participant_summary.csv").read_text() == "partial"

    lora_eval.score_condition(tmp_path, "empty", object(), raw_sha, "experiment")
    published = tmp_path / "results/empty/scoring_v6/participant_summary.csv"
    assert published.read_text() == "complete"
    assert (calls[0] / "participant_summary.csv").read_text() == "partial"
    assert lora_data.hash_file(raw) == raw_sha
    lora_eval.score_condition(tmp_path, "empty", object(), raw_sha, "experiment")
    assert len(calls) == 2
    published.write_text("changed")
    with pytest.raises(ValueError, match="Scored artifacts changed"):
        lora_eval.score_condition(tmp_path, "empty", object(), raw_sha, "experiment")


def test_scoring_recovers_completion_marker_after_atomic_publication(tmp_path, monkeypatch):
    from src import lora_eval, score_v6

    run = tmp_path / "runs/empty"
    run.mkdir(parents=True)
    marker = run / "score_complete.json"
    calls = []

    def score(condition, runs, results, cohort):
        out = results / condition / "scoring_v6"
        out.mkdir(parents=True)
        (out / "participant_summary.csv").write_text("complete")
        calls.append(condition)

    real_write_json = lora_eval.write_json

    def interrupt_marker(path, value):
        if path == marker:
            raise InterruptedError("stopped after publish before convenience marker")
        real_write_json(path, value)

    monkeypatch.setattr(score_v6, "score_run", score)
    monkeypatch.setattr(lora_eval, "write_json", interrupt_marker)
    with pytest.raises(InterruptedError):
        lora_eval.score_condition(tmp_path, "empty", object(), "raw-hash", "experiment")
    assert (tmp_path / "results/empty/score_complete.json").is_file()
    assert not marker.exists()
    monkeypatch.setattr(lora_eval, "write_json", real_write_json)
    lora_eval.score_condition(tmp_path, "empty", object(), "raw-hash", "experiment")
    assert marker.is_file() and calls == ["empty"]
    assert json.loads(marker.read_text()) == json.loads((tmp_path / "results/empty/score_complete.json").read_text())

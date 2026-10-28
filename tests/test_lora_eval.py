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


def test_paired_report_requires_exact_registered_cohort(tmp_path):
    import pandas as pd
    for condition, pids in (("shared", ["a", "b"]), ("profile", ["a", "c"])):
        out = tmp_path / "results" / condition / "scoring_v6"
        out.mkdir(parents=True)
        pd.DataFrame({"pid": pids, "model_accuracy": [.6, .7], "human_accuracy": [.8, .8]}).to_csv(
            out / "participant_summary.csv", index=False)
    with pytest.raises(ValueError, match="coverage"):
        summarize(tmp_path, ["shared", "profile"], ["a", "b"])

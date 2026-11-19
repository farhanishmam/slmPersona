"""Team-standard elicitation: Jay's renderer, request plan, and run guards."""

import json
import pathlib
import sys

import pandas as pd
import pytest

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT))

from src import conditions, prompts_v6, psii, score_v6
from src.backends import MockBackend

FIXTURE = ROOT / "data" / "fixtures" / "v6_empty_qwen3_8b"
V6_REQUESTS = ROOT / "data" / "processed" / "v6_requests.parquet"


def test_system_prompt_matches_ours():
    assert prompts_v6.SYSTEM_PROMPT == (ROOT / "prompts" / "system.txt").read_text().strip()


def test_max_tokens_per_type():
    assert prompts_v6.max_tokens_for({"QuestionType": "TE"}) == 16
    assert prompts_v6.max_tokens_for({"QuestionType": "MC"}) == 64
    assert prompts_v6.max_tokens_for({"QuestionType": "Slider", "Statements": [""]}) == 16
    assert prompts_v6.max_tokens_for({"QuestionType": "Slider", "Statements": ["a", "b"]}) == 128
    assert prompts_v6.max_tokens_for({"QuestionType": "Matrix"}) == 256


@pytest.mark.skipif(not ((FIXTURE / "replies_by_question.csv.gz").exists() and V6_REQUESTS.exists()),
                    reason="v6 fixture or v6_requests.parquet not built")
def test_registry_and_renderer_rebuild_every_jay_empty_request():
    """Our request plan + renderer + Qwen3 template give Jay's request_id for
    all 129,654 participant questions of his Empty run."""
    ours = pd.read_parquet(V6_REQUESTS)
    jay = pd.read_csv(FIXTURE / "replies_by_question.csv.gz", dtype={"pid": str}, keep_default_na=False)
    ours = ours.assign(pid=ours.pid.astype(str)).merge(
        jay[["pid", "request_order", "qid", "request_id"]], on=["pid", "request_order"],
        suffixes=("", "_jay"), validate="one_to_one")
    assert len(ours) == 129_654
    assert (ours.qid == ours.qid_jay).all()
    cache = {}
    for row in ours.itertuples():
        key = (row.question_json, row.context_text, row.max_tokens)
        if key not in cache:
            system, user = prompts_v6.render("", json.loads(row.question_json), row.context_text)
            cache[key] = prompts_v6.request_id_for(prompts_v6.qwen3_chat_prompt(system, user), row.max_tokens)
        assert cache[key] == row.request_id, (row.pid, row.request_order)
    assert len(set(cache.values())) == 482  # his EXPECTED_UNIQUE_REQUESTS (unrendered fields vary)
    assert not ours.question_json.str.contains('"Answers"').any()  # no truth reaches the model


def test_full_persona_text_is_blocked():
    with pytest.raises(SystemExit, match="Wave-4"):
        conditions.check_persona_source(conditions.get("persona_text_zero_shot"))
    conditions.check_persona_source(conditions.get("persona_text_zero_shot"), allow_leak=True)
    for name, cond in conditions.CONDITIONS.items():
        if name != "persona_text_zero_shot":
            conditions.check_persona_source(cond)
    assert conditions.get("full_text_persona").persona_source == "wave1_3_persona_text"


def test_default_elicitation():
    assert conditions.default_elicitation(conditions.get("full_text_persona")) == "v6_per_question"
    assert conditions.default_elicitation(conditions.get("psii_demographic")) == "v6_per_question"
    assert conditions.default_elicitation(conditions.get("rich_self_report_grounding_summary")) == "per_column"


def test_shuffled_donors_are_a_seeded_derangement():
    pids = list(range(1, 2059))
    d = psii.derangement(pids, 42)
    assert sorted(d) == pids and sorted(d.values()) == pids
    assert all(k != v for k, v in d.items())
    assert d == psii.derangement(list(reversed(pids)), 42)  # order-independent, seeded
    assert d != psii.derangement(pids, 43)


def test_mock_replies_follow_jay_contract():
    """The mock answers every v6 question type in a form his parser accepts."""
    from src import v6_core as core

    questions = [
        {"QuestionID": "q1", "QuestionType": "MC", "QuestionText": "Buy?", "Options": ["Yes", "No"]},
        {"QuestionID": "q2", "QuestionType": "Matrix", "QuestionText": "Rate", "Rows": ["a", "b", "c"],
         "Columns": ["Low", "High"]},
        {"QuestionID": "q3", "QuestionType": "Slider", "QuestionText": "Pct", "Statements": ["x", "y"],
         "Range": {"Min": 0, "Max": 100}},
        {"QuestionID": "q4", "QuestionType": "TE", "QuestionText": "How many?",
         "Settings": {"ContentType": "ValidNumber"}},
    ]
    parse = {"MC": core.parse_mc, "Matrix": core.parse_matrix, "Slider": core.parse_slider, "TE": core.parse_te}
    for q in questions:
        reply = MockBackend._reply(prompts_v6.user_message("", q))
        parsed = parse[q["QuestionType"]](reply, q)
        assert parsed["valid"] and parsed.get("position", 1) != 0, (q["QuestionType"], reply)


@pytest.mark.skipif(not ((FIXTURE / "replies_by_question.csv.gz").exists() and score_v6.WAVE_DIR.exists()),
                    reason="v6 fixture or wave_split not fetched")
def test_v6_run_is_scored_by_jays_path(tmp_path):
    """A run written in our v6_per_question format, holding Jay's Empty
    replies, reproduces his 2,058 participant scores through score_run."""
    jay = pd.read_csv(FIXTURE / "replies_by_question.csv.gz", dtype={"pid": str}, keep_default_na=False)
    ref = pd.read_csv(FIXTURE / "reference_participant_summary.csv", dtype={"pid": str})
    run = tmp_path / "runs" / "jay-empty-replay"
    run.mkdir(parents=True)
    (run / "run_config.json").write_text(json.dumps({
        "model": "Qwen/Qwen3-8B", "condition": "empty_persona_zero_shot",
        "elicitation": "v6_per_question", "cot": False, "temperature": 0.0}))
    with open(run / "raw.jsonl", "w") as f:
        for r in jay.itertuples():
            f.write(json.dumps({"pid": int(r.pid), "request_order": int(r.request_order), "qid": r.qid,
                                "item_id": f"v6:{int(r.request_order):02d}:{r.qid}", "raw_output": r.raw}) + "\n")
    meta = score_v6.score_run("jay-empty-replay", tmp_path / "runs", tmp_path / "results", strict=True)
    got = pd.read_csv(tmp_path / "results" / "jay-empty-replay" / "scoring_v6" / "participant_summary.csv",
                      dtype={"pid": str})
    cmp = ref.merge(got, on="pid", suffixes=("_ref", "_obs"), validate="one_to_one")
    for col in ("model_accuracy", "human_accuracy", "relative_accuracy"):
        assert (cmp[f"{col}_ref"] - cmp[f"{col}_obs"]).abs().max() <= 1e-12
    for col in ("expected_fields", "predicted_fields", "missing_fields", "invalid_question_objects", "n_tasks"):
        assert (cmp[f"{col}_ref"] == cmp[f"{col}_obs"]).all(), col
    assert abs(meta["mean_model_accuracy"] - 0.6536130896803167) <= 1e-12

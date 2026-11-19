"""PSII smoke-test tools: dev cohort, vector-bank digest, reply flags, the run
summary, the injection summary, and the Steerer inside a real Qwen3 generate()."""

import pathlib
import sys

import pytest

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import psii_injection_ratio as ratio  # noqa: E402
import psii_smoke_report as report  # noqa: E402
from src import psii  # noqa: E402


# --- dev cohort and vector-bank digest -----------------------------------------

def test_dev_cohort_is_seeded_and_independent_of_input_order():
    pids = list(range(1000, 3058))
    a = psii.dev_cohort(pids, n=200, seed=42)
    assert a == psii.dev_cohort(list(reversed(pids)), n=200, seed=42)
    assert len(a) == len(set(a)) == 200 and set(a) <= set(pids)
    assert a != psii.dev_cohort(pids, n=200, seed=43)


def test_bank_digest_changes_with_any_vector_file(tmp_path, monkeypatch):
    monkeypatch.setattr(psii, "VECTORS", tmp_path)
    bank = tmp_path / "m"
    bank.mkdir()
    (bank / "age_1.pt").write_bytes(b"a")
    (bank / "meta.json").write_text("{}")
    first = psii.bank_digest("m")
    assert first == psii.bank_digest("m")
    (bank / "age_1.pt").write_bytes(b"b")
    assert psii.bank_digest("m") != first


# --- reply flags -----------------------------------------------------------------

def row(text, qtype="TE", completion=3, max_tokens=16):
    return {"raw_output": text, "question_type": qtype, "completion_tokens": completion, "max_tokens": max_tokens}


def test_flags_catch_the_failures_of_earlier_psii_runs():
    assert report.reply_flags(row("Answer 1: 2\nAnswer 2: 5 or 6"))["range"]
    assert report.reply_flags(row("maybe 10-12"))["range"]
    assert report.reply_flags(row("1,200"))["comma_number"]
    assert report.reply_flags(row("7\n**or** 70", qtype="Slider"))["markdown"]
    assert report.reply_flags(row("75\n\n" * 6, qtype="Slider", completion=128, max_tokens=128))["repeated_lines"]
    # the same value on every line of a finished multi-slider answer is not a loop
    assert not report.reply_flags(row("50\n" * 10, qtype="Slider", completion=20, max_tokens=128))["repeated_lines"]
    assert report.reply_flags(row("I am a 30-49-year-old, self-employed individual", "Slider"))["describes_self"]
    assert report.reply_flags(row("!!!!!!!!"))["overflow_bangs"]
    assert report.reply_flags(row("<think>\n</think>12"))["think_text"]
    assert report.reply_flags(row("", completion=0))["empty"]
    assert report.reply_flags(row("12 13 14 15", completion=16, max_tokens=16))["cut_off"]


def test_flags_leave_clean_answers_alone():
    for text, qtype in [("12", "TE"), ("1. Agree\n2. Disagree", "Matrix"), ("1 - 40", "TE"),
                        ("2. 35", "Slider"), ("Very likely", "MC"), ("10 or more", "MC")]:
        flags = report.reply_flags(row(text, qtype))
        assert not any(flags.values()), (text, flags)


# --- run summary -------------------------------------------------------------------

def test_summarize_run_projects_cost_and_applies_jays_gate():
    rows = [dict(row("12"), pid=1, qid="QID9"), dict(row("Agree", "MC"), pid=1, qid="QID10"),
            dict(row("5 or 6"), pid=2, qid="QID9"), dict(row("blue", "MC"), pid=2, qid="QID10")]
    cost = {"by_stage": {"predict": {"calls": 4, "seconds": 2.0}}}
    meta = {"mean_model_accuracy": 0.6, "coverage": {"invalid_question_objects": 1, "zero_credit_unconvertible_fields": 1}}
    fields = [{"pid": "2", "qid": "QID10", "model_prediction": "0"},  # MC with no matching option
              {"pid": "1", "qid": "QID10", "model_prediction": "2"},
              {"pid": "1", "qid": "QID9", "model_prediction": "0"}]  # TE zero is a real answer
    s = report.summarize_run({"run_id": "r", "model": "Qwen/Qwen3-0.6B", "condition": "psii_demographic"},
                             cost, rows, meta, fields, units_per_hour=6.73)
    assert s["people"] == 2 and s["replies"] == 4
    assert s["seconds_per_call"] == 0.5
    assert s["full_run_hours"] == round(0.5 * report.FULL_CALLS / 3600, 1)
    assert s["full_run_units"] == round(0.5 * report.FULL_CALLS / 3600 * 6.73)
    assert s["format_gate"] == "failed" and s["unmatched_choice_fields"] == 1
    assert s["range"] == 1 and s["accuracy_pct"] == 60.0


def test_gate_passes_only_without_invalid_or_zero_credit_fields():
    meta = {"mean_model_accuracy": 0.5, "coverage": {"invalid_question_objects": 0, "zero_credit_unconvertible_fields": 0}}
    s = report.summarize_run({}, {}, [dict(row("3"), pid=1, qid="Q")], meta, [], 6.73)
    assert s["format_gate"] == "passed"
    assert report.summarize_run({}, {}, [dict(row("3"), pid=1, qid="Q")], None, [], 6.73)["format_gate"] is None


# --- injection summary -------------------------------------------------------------

def test_pick_prompts_spreads_over_the_request_list():
    assert ratio.pick_prompts(63, 4) == [0, 21, 41, 62]
    assert ratio.pick_prompts(3, 5) == [0, 1, 2]
    assert ratio.pick_prompts(10, 1) == [0]


def test_person_prompts_match_the_psii_run_prompts():
    if not (ROOT / "data" / "processed" / "v6_requests.parquet").exists():
        pytest.skip("no data/processed/v6_requests.parquet")
    from src import prompts_v6
    from src.run import build_v6_worklist

    demo, options = psii.load_demographics(), psii.load_attribute_options()
    pid = int(demo.index[0])
    req = build_v6_worklist([pid], None)
    profile = psii.render_profile(demo.loc[pid], options)
    got = ratio.person_prompts(req, pid, profile, 4)
    assert len(got) == 4 and len({r.request_order for r, _, _ in got}) == 4
    for r, system, user in got:
        assert system == prompts_v6.SYSTEM_PROMPT
        assert user.startswith("Persona Profile:\n" + profile + "\n\nNew Survey Question:\n")
        assert '"Answers":' not in r.question_json  # Wave answers are stripped from the requests


def test_layer_summary_ratios():
    recs = [{"layer": 5, "hidden_norm": 100.0, "injection_norm": 30.0, "noise_norm": 40.0},
            {"layer": 5, "hidden_norm": 100.0, "injection_norm": 10.0, "noise_norm": 40.0}]
    s = ratio.layer_summary(recs)["5"]
    assert s["injection_ratio_median"] == pytest.approx(0.2)
    assert s["injection_ratio_max"] == pytest.approx(0.3)
    assert s["injection_plus_noise_ratio_median"] == pytest.approx((0.5 + (10 ** 2 + 40 ** 2) ** 0.5 / 100) / 2)


# --- the Steerer inside a real Qwen3 generate() -----------------------------------

torch = pytest.importorskip("torch")


def tiny_qwen3():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3ForCausalLM"):
        pytest.skip("this transformers has no Qwen3")
    cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
                                   num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                   max_position_embeddings=128)
    torch.manual_seed(0)
    return transformers.Qwen3ForCausalLM(cfg).eval()


def generate(model, ids, steer=None):
    import contextlib

    ctx = psii.Steerer(model, *steer) if steer else contextlib.nullcontext()
    with torch.no_grad(), ctx:
        return model.generate(ids, max_new_tokens=6, do_sample=False, pad_token_id=0)[0, ids.shape[1]:].tolist()


def test_steerer_sees_prompt_once_then_one_token_per_step_in_qwen3_generate():
    model = tiny_qwen3()
    ids = torch.tensor([[1, 5, 9, 13, 17, 21, 25]])
    lengths = []
    handle = model.model.layers[2].register_forward_hook(
        lambda _m, _i, out: lengths.append((out[0] if isinstance(out, tuple) else out).shape[1]))
    try:
        generate(model, ids, ({2: torch.ones(16)}, 1.0, 0.0, 0))
    finally:
        handle.remove()
    # prefill covers the whole prompt; every decode forward passes only the newest token
    assert lengths[0] == ids.shape[1] and set(lengths[1:]) == {1} and len(lengths) >= 2


def test_zero_vector_matches_no_steering_and_a_large_vector_changes_output():
    # Jay's zero-path audit: an exact-zero vector through the steering path must
    # give the same tokens as no steering at all
    model = tiny_qwen3()
    ids = torch.tensor([[3, 8, 2, 40, 11]])
    plain = generate(model, ids)
    assert generate(model, ids, ({1: torch.zeros(16)}, 2.0, 0.0, 0)) == plain
    big = torch.randn(16, generator=torch.Generator().manual_seed(1)) * 50
    assert generate(model, ids, ({1: big}, 2.0, 0.0, 0)) != plain

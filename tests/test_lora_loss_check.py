"""Checks for the support-loss positive control (scripts/lora_loss_check.py)."""

import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.lora_data import hash_file  # noqa: E402
from src.lora_eval import derangement  # noqa: E402
from src.lora_train import canonical_hash  # noqa: E402

spec = importlib.util.spec_from_file_location("lora_loss_check", ROOT / "scripts" / "lora_loss_check.py")
lc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lc)

REVISION = "a" * 40


def message_row(pid, qid, answer):
    return {"pid": pid, "qid": qid, "context_qids": [], "messages": [
        {"role": "system", "content": "Simulate the person"},
        {"role": "user", "content": f"Which option {qid} ?"},
        {"role": "assistant", "content": answer}]}


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def make_bundle(campaign, splits, answer):
    """Bundle with manifest file hashes, as lora_data.load_manifest requires."""
    bundle = campaign / "bundle"
    pids = sorted(splits)
    for pid in pids:
        for split in ("train", "validation"):
            write_rows(bundle / "personal" / pid / f"{split}.jsonl",
                       [message_row(pid, q, answer(pid, q)) for q in splits[pid][split]])
    files = {str(p.relative_to(bundle)): hash_file(p) for p in sorted(bundle.rglob("*")) if p.is_file()}
    manifest = {"schema_version": 1, "files": files, "evaluation_pids": pids,
                "personal_question_splits": splits, "excluded_evaluation_qids": ["BENCHMARK"]}
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    return bundle


def make_protocol(campaign, model, pids):
    protocol = {"study": lc.STUDY, "models": [{"model": model, "revision": REVISION}],
                "bundle_sha256": hash_file(campaign / "bundle" / "manifest.json"), "evaluation_pids": pids,
                "donor_map": derangement(pids, 42), "seed": 42}
    (campaign / "final_protocol.json").write_text(json.dumps(protocol))


def make_fake_adapter(campaign, model, pid, eval_loss):
    """Adapter records exactly as lora_train writes them, with placeholder weights."""
    target = campaign / lc.short_name(model) / "adapters" / "personal" / pid
    adapter = target / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_model.safetensors").write_bytes(f"weights-{pid}".encode())
    bundle = campaign / "bundle"
    config = {"model": model, "model_revision": REVISION, "manifest_sha256": hash_file(bundle / "manifest.json"),
              "mode": "personal", "pid": pid,
              "validation_data_sha256": hash_file(bundle / "personal" / pid / "validation.jsonl"),
              "hyperparameters": {"rank": 8, "alpha": 16, "target_modules": ["q_proj", "v_proj"],
                                  "dtype": "bfloat16", "max_length": 8192}}
    (target / "training_config.json").write_text(json.dumps(config))
    result = {**{k: config[k] for k in ("model", "model_revision", "manifest_sha256", "mode", "pid")},
              "status": "complete", "config_sha256": canonical_hash(config),
              "adapter_sha256": {"adapter_model.safetensors": hash_file(adapter / "adapter_model.safetensors")},
              "validation_metrics": {"eval_loss": eval_loss}}
    (target / "training_result.json").write_text(json.dumps(result))


def unit(*parts):
    digest = hashlib.sha256(":".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64 * 2 - 1


class FakeScorer:
    """Loss = 2.0 without adapter, 1.5 with any adapter, minus `effect` for the person's own adapter."""
    hardware = "fake"

    def __init__(self, effect, noise):
        self.effect, self.noise, self.owner, self.activations = effect, noise, None, 0

    def value(self, owner, pid, qid):
        jitter = self.noise * unit(owner, pid, qid)
        if owner is None:
            return 2.0 + jitter
        return 1.5 - (self.effect if owner == pid else 0.0) + jitter

    def encode(self, row, max_length):
        return {"pid": row["pid"], "qid": row["qid"], "input_ids": [1, 2, 3], "labels": [-100, 2, 3]}

    def activate(self, adapter):
        self.activations += 1
        self.owner = None if adapter is None else Path(adapter).parent.name

    def losses(self, encoded):
        return [self.value(self.owner, e["pid"], e["qid"]) for e in encoded]


def fake_campaign(tmp_path, n=30, n_questions=40, held_out=10, effect=0.3, noise=0.2, recorded_shift=0.0):
    campaign = tmp_path / "drive" / lc.STUDY
    model = "Qwen/fake-0.6B"
    pids = sorted(str(100 + i) for i in range(n))
    qids = [f"Q{i}" for i in range(n_questions)]
    splits = {}
    for pid in pids:
        validation = sorted(random.Random(pid).sample(qids, held_out))
        splits[pid] = {"validation": validation, "train": sorted(set(qids) - set(validation))}
    make_bundle(campaign, splits, lambda pid, q: "Option A")
    make_protocol(campaign, model, pids)
    scorer = FakeScorer(effect, noise)
    for pid in pids:
        recorded = sum(scorer.value(pid, pid, q) for q in splits[pid]["validation"]) / held_out
        make_fake_adapter(campaign, model, pid, recorded + recorded_shift)
    return campaign, model, scorer


def arguments(campaign, model, output, *extra):
    return lc.parser().parse_args(["--campaign", str(campaign), "--model", model, "--output", str(output),
                                   "--strangers", "5", "--device", "cpu", *extra])


def test_stranger_plan_starts_with_registered_donor_and_never_repeats_or_self():
    pids = [str(i) for i in range(50)]
    donor = derangement(pids, 42)
    plan = lc.stranger_plan(pids, donor, 10)
    assert plan == lc.stranger_plan(pids, donor, 10)
    for pid, strangers in plan.items():
        assert strangers[0] == donor[pid] and len(strangers) == 10
        assert len(set(strangers)) == 10 and pid not in strangers
    with pytest.raises(ValueError):
        lc.stranger_plan(pids, donor, 50)


def test_clean_questions_exclude_everything_the_stranger_trained_on():
    splits = {"1": {"validation": ["A", "B", "C"], "train": ["D", "E"]},
              "2": {"validation": ["C", "D"], "train": ["A", "B", "E"]}}
    assert lc.clean_qids(splits, "1", "2") == ["C"]
    assert lc.clean_qids(splits, "2", "1") == ["C"]


def test_output_inside_campaign_is_refused(tmp_path):
    campaign, model, scorer = fake_campaign(tmp_path, n=6, n_questions=12, held_out=4)
    for inside in (campaign, campaign / "Qwen3-0.6B" / "losscheck", campaign.parent):
        with pytest.raises(ValueError, match="outside the campaign"):
            lc.run(arguments(campaign, model, inside), lambda *a: scorer)


def test_person_specific_effect_is_detected_and_reproduces_recorded_loss(tmp_path):
    campaign, model, scorer = fake_campaign(tmp_path, effect=0.3)
    output = tmp_path / "losscheck"
    before = {p: hash_file(p) for p in campaign.rglob("*") if p.is_file()}
    summary = lc.run(arguments(campaign, model, output), lambda *a: scorer)
    assert {p: hash_file(p) for p in campaign.rglob("*") if p.is_file()} == before  # campaign is read only
    assert summary["integrity_gate"]["passed"] and summary["integrity_gate"]["max_abs_diff"] < 1e-12
    assert summary["primary"]["reading"] == "own_better"
    assert summary["primary"]["mean"] == pytest.approx(0.3, abs=0.05)
    assert summary["secondary"]["personal_gap"]["mean"] == pytest.approx(0.8, abs=0.05)
    assert summary["secondary"]["generic_gap"]["mean"] == pytest.approx(0.5, abs=0.05)
    assert summary["secondary"]["rho_loss"]["mean"] == pytest.approx(0.3 / 0.8, abs=0.05)
    assert summary["deviations"] and summary["design"]["bootstrap"] == {"replicates": 10000, "seed": 42}
    # Recomputing from saved records gives the same numbers.
    again = lc.run(lc.parser().parse_args(["--output", str(output), "--summarize-only"]))
    assert again["primary"] == summary["primary"] and again["secondary"] == summary["secondary"]


def test_no_person_specific_learning_reads_as_no_detectable_difference(tmp_path):
    campaign, model, scorer = fake_campaign(tmp_path, effect=0.0)
    summary = lc.run(arguments(campaign, model, tmp_path / "losscheck"), lambda *a: scorer)
    low, high = summary["primary"]["ci95"]
    assert low < 0 < high and summary["primary"]["reading"] == "no_detectable_difference"
    assert summary["secondary"]["win_rate"]["mean"] == pytest.approx(0.5, abs=0.1)


def test_failed_loss_reproduction_blocks_any_reading(tmp_path):
    campaign, model, scorer = fake_campaign(tmp_path, effect=0.3, recorded_shift=0.05)
    summary = lc.run(arguments(campaign, model, tmp_path / "losscheck"), lambda *a: scorer)
    assert not summary["integrity_gate"]["passed"]
    assert summary["primary"]["reading"] == "not_interpretable"


def test_smoke_limit_withholds_outcome_and_full_run_resumes(tmp_path, capsys):
    campaign, model, scorer = fake_campaign(tmp_path, effect=0.3)
    output = tmp_path / "losscheck"
    assert lc.run(arguments(campaign, model, output, "--limit", "3"), lambda *a: scorer) is None
    assert len(list((output / "people").glob("*.json"))) == 3 and not (output / "summary.json").exists()
    assert "Outcome withheld" in capsys.readouterr().out
    first = scorer.activations
    summary = lc.run(arguments(campaign, model, output), lambda *a: scorer)
    assert summary["n_participants"] == 30
    per_person = first / 3
    assert scorer.activations - first == pytest.approx(per_person * 27, rel=0.25)


def test_resume_rejects_changed_design_and_dry_run_writes_nothing(tmp_path):
    campaign, model, scorer = fake_campaign(tmp_path, n=8, n_questions=16, held_out=4)
    output = tmp_path / "losscheck"
    assert lc.run(arguments(campaign, model, output, "--dry-run"), lambda *a: scorer) is None
    assert not output.exists()
    lc.run(arguments(campaign, model, output, "--limit", "2"), lambda *a: scorer)
    changed = lc.parser().parse_args(["--campaign", str(campaign), "--model", model, "--output", str(output),
                                      "--strangers", "4", "--device", "cpu"])
    with pytest.raises(ValueError, match="Resume rejected"):
        lc.run(changed, lambda *a: scorer)


def test_tampered_adapter_or_bundle_is_refused(tmp_path):
    campaign, model, scorer = fake_campaign(tmp_path, n=6, n_questions=12, held_out=4)
    weights = campaign / "fake-0.6B" / "adapters" / "personal" / "102" / "adapter" / "adapter_model.safetensors"
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="files have changed"):
        lc.run(arguments(campaign, model, tmp_path / "a"), lambda *a: scorer)
    campaign, model, scorer = fake_campaign(tmp_path / "second", n=6, n_questions=12, held_out=4)
    held_out = campaign / "bundle" / "personal" / "101" / "validation.jsonl"
    held_out.write_text(held_out.read_text().replace("Option A", "Option B", 1))
    with pytest.raises(ValueError, match="missing or changed"):
        lc.run(arguments(campaign, model, tmp_path / "b"), lambda *a: scorer)


def test_real_peft_scoring_reproduces_trainer_eval_loss_and_swaps_adapters_exactly(tmp_path):
    """Tiny offline Qwen3: train real adapters with src.lora_train, then score them with TorchScorer."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    tokenizers = pytest.importorskip("tokenizers")
    from src import lora_train

    model_dir = tmp_path / "tiny-qwen3"
    torch.manual_seed(0)
    words = ["system", "user", "assistant", "Simulate", "the", "person", "Which", "option", "?", "Option",
             "A", "B", "C", *[f"Q{i}" for i in range(8)]]
    vocab = {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3, **{w: i + 4 for i, w in enumerate(words)}}
    cfg = transformers.Qwen3Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                   head_dim=8, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    transformers.Qwen3ForCausalLM(cfg).save_pretrained(model_dir)
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]",
                                                eos_token="[EOS]")
    fast.chat_template = ("{% for message in messages %}{{ message['role'] + ' ' + message['content'] + '\\n' }}"
                          "{% endfor %}{% if add_generation_prompt %}{{ 'assistant ' }}{% endif %}")
    fast.save_pretrained(model_dir)

    campaign = tmp_path / "drive" / lc.STUDY
    model = str(model_dir)
    pids = ["1", "2", "3", "4"]
    qids = [f"Q{i}" for i in range(8)]
    splits = {pid: {"validation": sorted(random.Random(pid).sample(qids, 3))} for pid in pids}
    for pid in pids:
        splits[pid]["train"] = sorted(set(qids) - set(splits[pid]["validation"]))
    make_bundle(campaign, splits, lambda pid, q: "Option " + "ABC"[(int(pid) + int(q[1:])) % 3])
    make_protocol(campaign, model, pids)
    adapters = campaign / "tiny-qwen3" / "adapters"
    lora_train.main(["--bundle", str(campaign / "bundle"), "--mode", "personal", "--output", str(adapters),
                     "--model", model, "--revision", REVISION, "--device", "cpu", "--dtype", "float32",
                     "--epochs", "3", "--gradient-accumulation", "1", "--learning-rate", "0.05",
                     "--max-length", "128", "--save-steps", "100"])

    output = tmp_path / "losscheck"
    summary = lc.run(lc.parser().parse_args(["--campaign", str(campaign), "--model", model,
                                             "--output", str(output), "--strangers", "3", "--device", "cpu"]))
    assert summary["integrity_gate"]["passed"]
    assert summary["integrity_gate"]["max_abs_diff"] < 1e-5

    # The swapped slot must equal a freshly loaded adapter, and "base" must be the untouched model.
    row = json.loads((output / "people" / "3.json").read_text())
    scorer = lc.TorchScorer(model, REVISION, "float32", "cpu", adapters / "personal" / "1" / "adapter")
    encoded = [scorer.encode(r, 128) for r in
               [json.loads(x) for x in (campaign / "bundle/personal/3/validation.jsonl").read_text().splitlines()]]
    fresh = peft.PeftModel.from_pretrained(transformers.Qwen3ForCausalLM.from_pretrained(model_dir),
                                           adapters / "personal" / "3" / "adapter").eval()
    plain = transformers.Qwen3ForCausalLM.from_pretrained(model_dir).eval()
    for item, saved in zip(encoded, row["examples"]):
        ids, labels = torch.tensor([item["input_ids"]]), torch.tensor([item["labels"]])
        with torch.no_grad():
            assert float(fresh(input_ids=ids, labels=labels).loss) == pytest.approx(saved["own"], abs=1e-6)
            assert float(plain(input_ids=ids, labels=labels).loss) == pytest.approx(saved["base"], abs=1e-6)
    stranger = row["strangers"][0]
    fresh_stranger = peft.PeftModel.from_pretrained(transformers.Qwen3ForCausalLM.from_pretrained(model_dir),
                                                    adapters / "personal" / stranger["pid"] / "adapter").eval()
    for item, saved in zip(encoded, stranger["losses"]):
        ids, labels = torch.tensor([item["input_ids"]]), torch.tensor([item["labels"]])
        with torch.no_grad():
            assert float(fresh_stranger(input_ids=ids, labels=labels).loss) == pytest.approx(saved, abs=1e-6)

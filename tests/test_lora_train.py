"""CPU regression checks for completion labels, split boundaries and safe resume."""

import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.lora_train import (encode_example, encode_rows, ensure_run_directory, padded_batch,
                            training_targets, validate_rows, validate_adapter, canonical_hash, sha256)


class Tokenizer:
    eos_token_id = 9

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
        assert [m["role"] for m in messages] == ["system", "user"]
        return "prefix"

    def encode(self, text, **kwargs):
        assert kwargs == {"add_special_tokens": False}
        return [1, 2, 3] if text == "prefix" else [7, 8]


def row(pid="1", qid="Q1"):
    return {"pid": pid, "qid": qid, "messages": [
        {"role": "system", "content": "Simulate the person"},
        {"role": "user", "content": "Which option?"},
        {"role": "assistant", "content": "Option A"}]}


def test_only_completion_and_end_token_have_labels():
    item = encode_example(row(), Tokenizer(), 6)
    assert item["input_ids"] == [1, 2, 3, 7, 8, 9]
    assert item["labels"] == [-100, -100, -100, 7, 8, 9]
    assert item["attention_mask"] == [1] * 6


def test_padding_does_not_erase_real_eos_when_pad_is_eos():
    a = encode_example(row(), Tokenizer(), 6)
    b = {"input_ids": [1, 9], "labels": [-100, 9], "attention_mask": [1, 1]}
    batch = padded_batch([a, b], 9)
    assert batch["labels"][1] == [-100, 9, -100, -100, -100, -100]
    assert batch["attention_mask"][1] == [1, 1, 0, 0, 0, 0]


def test_overlength_never_silently_truncates():
    assert encode_example(row(), Tokenizer(), 5) is None
    with pytest.raises(ValueError, match="no text was truncated"):
        encode_rows([row()], Tokenizer(), 5, 0.05)


def test_shared_split_rejects_test_participant_and_overlap():
    manifest = {"splits": {"train": ["1"], "validation": ["2"], "test": ["3"]}}
    validate_rows([row("1")], [row("2")], manifest, "shared", None)
    with pytest.raises(ValueError, match="outside its split"):
        validate_rows([row("3")], [row("2")], manifest, "shared", None)
    with pytest.raises(ValueError, match="Question identities overlap"):
        validate_rows([row("1")], [row("1")], manifest, "shared", None)


def test_personal_split_rejects_wrong_person_and_question_overlap():
    validate_rows([row()], [row(qid="Q2")], {}, "personal", "1")
    with pytest.raises(ValueError, match="only its own"):
        validate_rows([row()], [row("2", "Q2")], {}, "personal", "1")
    with pytest.raises(ValueError, match="Question identities overlap"):
        validate_rows([row()], [row()], {}, "personal", "1")


def test_training_rejects_heldout_answers_and_target_in_context():
    manifest = {"excluded_evaluation_qids": ["QHOLDOUT"],
                "splits": {"train": ["1"], "validation": ["2"], "test": ["3"]}}
    with pytest.raises(ValueError, match="Held-out evaluation"):
        validate_rows([row(qid="QHOLDOUT")], [row("2")], manifest, "shared", None)
    with pytest.raises(ValueError, match="Held-out evaluation"):
        validate_rows([{**row(), "context_qids": ["QHOLDOUT"]}], [row("2")], manifest, "shared", None)
    with pytest.raises(ValueError, match="own profile context"):
        validate_rows([{**row(), "context_qids": ["Q1"]}], [row("2")], manifest, "shared", None)
    with pytest.raises(ValueError, match="without persona context"):
        validate_rows([{**row(), "context_qids": ["Q3"]}], [row(qid="Q2")], manifest, "personal", "1")


def test_personal_targets_only_use_frozen_evaluation_pids():
    manifest = {"evaluation_pids": ["10", "20"]}
    assert training_targets(manifest, "personal", None) == [("personal/10", "10"), ("personal/20", "20")]
    with pytest.raises(ValueError, match="unique members"):
        training_targets(manifest, "personal", ["30"])
    with pytest.raises(ValueError, match="--pid"):
        training_targets(manifest, "shared", ["10"])


def checkpoint_at(target):
    p = target / "checkpoints" / "checkpoint-1"
    p.mkdir(parents=True)
    for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "adapter_config.json",
                 "adapter_model.safetensors", "rng_state.pth"):
        (p / name).write_text("{}")
    return p


def test_run_refuses_overwrite_and_resume_with_different_data(tmp_path):
    target = tmp_path / "shared"
    config = {"model_revision": "a" * 40, "manifest_sha256": "original"}
    ensure_run_directory(target, config, None)
    with pytest.raises(FileExistsError):
        ensure_run_directory(target, config, None)
    checkpoint = checkpoint_at(target)
    ensure_run_directory(target, config, checkpoint)
    with pytest.raises(ValueError, match="configuration mismatch"):
        ensure_run_directory(target, {**config, "manifest_sha256": "changed"}, checkpoint)
    with pytest.raises(ValueError, match="this run"):
        ensure_run_directory(target, config, tmp_path / "unrelated" / "checkpoint-1")
    (target / "training_result.json").write_text(json.dumps({"status": "complete"}))
    with pytest.raises(FileExistsError, match="final output"):
        ensure_run_directory(target, config, checkpoint)


def test_incomplete_checkpoint_cannot_resume(tmp_path):
    target = tmp_path / "shared"
    ensure_run_directory(target, {}, None)
    checkpoint = checkpoint_at(target)
    (checkpoint / "rng_state.pth").unlink()
    with pytest.raises(ValueError, match="RNG"):
        ensure_run_directory(target, {}, checkpoint)


def test_adapter_validation_catches_wrong_person_and_tampered_weights(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "manifest.json").write_text("{}")
    adapter = tmp_path / "personal" / "1" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_model.safetensors").write_bytes(b"original")
    config = {"model": "Qwen/model", "model_revision": "a" * 40,
              "manifest_sha256": sha256(bundle / "manifest.json"), "mode": "personal", "pid": "1"}
    (adapter.parent / "training_config.json").write_text(json.dumps(config))
    result = {**config, "status": "complete", "config_sha256": canonical_hash(config),
              "adapter_sha256": {"adapter_model.safetensors": sha256(adapter / "adapter_model.safetensors")}}
    (adapter.parent / "training_result.json").write_text(json.dumps(result))
    assert validate_adapter(adapter, bundle, "Qwen/model", "a" * 40, "personal", "1") == config
    with pytest.raises(ValueError, match="does not match"):
        validate_adapter(adapter, bundle, "Qwen/model", "a" * 40, "personal", "2")
    (adapter / "adapter_model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="files have changed"):
        validate_adapter(adapter, bundle, "Qwen/model", "a" * 40, "personal", "1")


def test_tiny_offline_training_freezes_base_and_roundtrips_adapter(tmp_path):
    """Exercise the real Trainer/PEFT path without downloading a model or GPU."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    tokenizers = pytest.importorskip("tokenizers")
    from src.lora_train import parser, train_one

    model_dir = tmp_path / "tiny-qwen3"
    torch.manual_seed(42)
    cfg = transformers.Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                                  num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                  head_dim=8, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    base = transformers.Qwen3ForCausalLM(cfg)
    base.save_pretrained(model_dir)
    vocab = {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3,
             "system": 4, "user": 5, "assistant": 6, "Option": 7, "A": 8}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]",
                                                pad_token="[PAD]", eos_token="[EOS]")
    fast.chat_template = ("{% for message in messages %}{{ message['role'] + ' ' + message['content'] + '\\n' }}"
                          "{% endfor %}{% if add_generation_prompt %}{{ 'assistant ' }}{% endif %}")
    fast.save_pretrained(model_dir)
    args = parser().parse_args(["--bundle", str(tmp_path / "bundle"), "--mode", "shared",
                               "--output", str(tmp_path / "outputs"), "--model", str(model_dir),
                               "--revision", "a" * 40, "--device", "cpu", "--dtype", "float32",
                               "--max-steps", "2", "--gradient-accumulation", "1",
                               "--save-steps", "1", "--learning-rate", "0.01"])
    config = {"pid": None, "manifest_sha256": "fixture", "deviations": ["tiny offline test"]}
    target = args.output / "shared"
    result = train_one(args, target, config, [row(), row(qid="Q2")], [row(qid="Q3")], None)
    assert result["status"] == "complete"
    assert result["validation_metrics"]["eval_loss"] > 0
    assert json.loads((target / "adapter" / "adapter_config.json").read_text())["revision"] == "a" * 40
    model = peft.PeftModel.from_pretrained(transformers.Qwen3ForCausalLM.from_pretrained(model_dir),
                                           target / "adapter").eval()
    base.eval()
    for name, value in model.base_model.model.named_parameters():
        if "lora_" not in name:
            assert torch.equal(value, base.state_dict()[name.replace(".base_layer.", ".")])
    ids = torch.tensor([[1, 7, 8, 2]])
    with torch.no_grad():
        assert not torch.equal(base(ids).logits, model(ids).logits)
    assert (target / "checkpoints" / "checkpoint-2" / "rng_state.pth").is_file()
    # A second person starts from the same base/seed. Identical support data
    # must reproduce the adapter exactly, not continue fitting the first one.
    args.mode = "personal"
    again = train_one(args, args.output / "personal" / "1", {**config, "pid": "1"},
                     [row(), row(qid="Q2")], [row(qid="Q3")], None)
    assert again["adapter_sha256"]["adapter_model.safetensors"] == result["adapter_sha256"]["adapter_model.safetensors"]

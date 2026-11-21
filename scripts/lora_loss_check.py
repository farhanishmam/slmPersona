"""Support-loss positive control for the final 200-person personal-LoRA study.

Question: did each personal adapter learn something about ITS person that carries
over to questions it never trained on? The benchmark contrast (own vs stranger
adapter, v6 grader) cannot tell "the adapter learned nothing personal" apart from
"it learned the person, but that does not move the 17 benchmark tasks". This
check measures the learning directly, without generation or the grader.

For every registered participant i at one model size:

  data      i's 25 held-out support QuestionIDs (bundle/personal/<i>/validation.jsonl):
            Waves 1-3 persona questions only; benchmark questions are globally excluded.
  adapters  none (base model), own (theta_i), and 10 strangers: the registered donor
            used by the benchmark's shuffled condition plus 9 extra strangers drawn
            with a fixed seed from the other 198 participants. The same strangers are
            used at every model size.
  loss      teacher-forced mean negative log-likelihood per answer token (EOS
            included), averaged over examples. At evaluation batch size 1 this is
            exactly the Trainer's eval_loss recorded when each adapter was trained.
  clean     for stranger s: i's held-out questions that s did NOT train on. Own never
            trained on any of i's held-out questions, so on a clean question neither
            adapter has seen the question.

PRIMARY (fixed before any loss-check outcome was computed)
  identity gap   D_i = mean over (stranger s, clean example e) of loss_s(e) - loss_own(e).
                 Positive means i's own adapter fits i's unseen answers better.
  interval       95% paired participant bootstrap of mean_i D_i: 10,000 replicates,
                 seed 42, one shared resample per replicate (src.score_v6).
  reading        lower bound > 0   -> own_better: person-specific learning that transfers
                 interval spans 0  -> no_detectable_difference
                 upper bound < 0   -> stranger_better (unexpected; inspect)
  gate           own-adapter loss on i's full held-out set must reproduce the eval_loss
                 recorded at training time within 0.01 for every participant; otherwise
                 the run is not interpretable.

SECONDARY (descriptive, also fixed in advance)
  personal gap (base - own) and generic gap (base - stranger) on the same clean
  examples; rho_loss = identity gap / personal gap; per-example win rate of own over
  stranger (chance 0.5); the registered donor alone on its clean questions; and the
  registered donor on all 25 held-out questions. It trained on about 80% of those
  with its own person's answers, so that last contrast is tilted toward the stranger.

The campaign folder is only read; the script refuses to write inside it.

  python scripts/lora_loss_check.py --campaign <drive>/lora-final-paper-holdout-n200-001 \
      --model Qwen/Qwen3-0.6B --output <drive>/lora-loss-check-001/Qwen3-0.6B [--dry-run | --limit 5]
  python scripts/lora_loss_check.py --output <dir> --summarize-only
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import random
import re
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import lora_data, lora_eval, lora_train  # noqa: E402  (frozen modules: imported, never edited)

SCHEMA_VERSION = 1
STUDY = "lora-final-paper-holdout-n200-001"
N_STRANGERS = 10
STRANGER_SEED = "lora-loss-check-strangers-v1"
INTEGRITY_TOLERANCE = 0.01
SLOT = "losscheck"
READINGS = {
    "own_better": "Own adapters fit their own person's unseen support answers better than strangers' "
                  "adapters do: person-specific learning that transfers to unseen questions.",
    "no_detectable_difference": "No detectable person-specific transfer: on questions neither adapter "
                                "trained on, own adapters fit no better than strangers' adapters.",
    "stranger_better": "Strangers' adapters fit better than own adapters (unexpected; inspect before use).",
    "not_interpretable": "Integrity gate failed: own-adapter loss did not reproduce the training-time "
                         "validation loss, so no reading is made.",
}
DEVIATIONS = [
    "Positive-control loss check added after the 0.6B benchmark result was seen; its design and reading "
    "rule were fixed before any loss-check outcome was computed.",
    "Uses each participant's 25 held-out support QuestionIDs (Waves 1-3 persona questions); no benchmark "
    "question is used.",
    "Teacher-forced answer-token loss, not generated answers scored by the frozen v6 grader.",
    "Primary contrast pools 10 strangers (registered donor plus 9 seeded extras) on questions neither "
    "adapter trained on; the benchmark used only the registered donor.",
    "Run in a separate runtime from the campaign with the same pinned packages; the GPU may differ from "
    "training, which the eval_loss reproduction gate checks.",
]


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def short_name(model: str) -> str:
    return model.rstrip("/").split("/")[-1]


def mean(values) -> float:
    values = list(values)
    if not values:
        raise ValueError("mean of no values")
    return sum(values) / len(values)


# --------------------------------------------------------------------------- design
def stranger_plan(pids: list[str], donor: dict[str, str], k: int = N_STRANGERS) -> dict[str, list[str]]:
    """Registered donor first, then k-1 seeded extras. Independent of model size."""
    if not 1 <= k <= len(pids) - 1:
        raise ValueError("Number of strangers must be between 1 and the cohort size minus one")
    plan = {}
    for pid in pids:
        others = sorted(p for p in pids if p not in (pid, donor[pid]))
        plan[pid] = [donor[pid], *random.Random(f"{STRANGER_SEED}:{pid}").sample(others, k - 1)]
    return plan


def clean_qids(splits: dict, pid: str, stranger: str) -> list[str]:
    """Person pid's held-out questions that the stranger's adapter did not train on."""
    return sorted(set(splits[pid]["validation"]) - set(splits[stranger]["train"]))


def guard_location(output: Path, campaign: Path) -> None:
    out, camp = Path(output).resolve(), Path(campaign).resolve()
    if out == camp or camp in out.parents or out in camp.parents:
        raise ValueError("Output must be outside the campaign folder (and not one of its parents)")


# --------------------------------------------------------------------------- inputs
def load_inputs(campaign: Path, model: str) -> dict:
    campaign = Path(campaign)
    protocol_path = campaign / "final_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    if campaign.name != STUDY or protocol.get("study") != STUDY:
        raise ValueError(f"Not the registered final campaign {STUDY}")
    entries = [m for m in protocol["models"] if m["model"] == model]
    if len(entries) != 1:
        raise ValueError(f"{model} is not one registered model of this campaign")
    revision = entries[0]["revision"]
    bundle = campaign / "bundle"
    if lora_data.hash_file(bundle / "manifest.json") != protocol["bundle_sha256"]:
        raise ValueError("Bundle manifest differs from the frozen final protocol")
    manifest = lora_data.load_manifest(bundle)  # re-hashes every bundle file
    pids = [str(p) for p in protocol["evaluation_pids"]]
    if pids != [str(p) for p in manifest["evaluation_pids"]] or len(pids) != len(set(pids)):
        raise ValueError("Registered participants differ between protocol and bundle")
    donor = {str(k): str(v) for k, v in protocol["donor_map"].items()}
    if donor != lora_eval.derangement(pids, protocol["seed"]):
        raise ValueError("Frozen donor map is not the registered derangement")
    experiment = campaign / short_name(model) / "evaluation" / "experiment.json"
    if experiment.is_file() and json.loads(experiment.read_text()).get("donor_map") != donor:
        raise ValueError("Benchmark evaluation used a different donor map")
    splits = {str(k): v for k, v in manifest["personal_question_splits"].items()}
    if set(splits) != set(pids):
        raise ValueError("Personal question splits do not cover exactly the registered participants")
    return {"campaign": campaign, "protocol": protocol, "protocol_sha256": lora_data.hash_file(protocol_path),
            "bundle": bundle, "manifest": manifest, "model": model, "revision": revision, "pids": pids,
            "donor": donor, "splits": splits, "adapters": campaign / short_name(model) / "adapters" / "personal"}


def validate_adapters(inputs: dict) -> tuple[dict, dict]:
    """Every adapter must be complete, unchanged and trained on the validation file scored here."""
    records, reference = {}, None
    for pid in inputs["pids"]:
        adapter = inputs["adapters"] / pid / "adapter"
        config = lora_train.validate_adapter(adapter, inputs["bundle"], inputs["model"], inputs["revision"],
                                             mode="personal", pid=pid)
        result = json.loads((adapter.parent / "training_result.json").read_text())
        validation = inputs["bundle"] / "personal" / pid / "validation.jsonl"
        if config.get("validation_data_sha256") != lora_data.hash_file(validation):
            raise ValueError(f"Adapter {pid} was validated on different held-out data")
        hp = config["hyperparameters"]
        shape = {k: hp[k] for k in ("rank", "alpha", "target_modules", "dtype", "max_length")}
        if reference is None:
            reference = shape
        elif shape != reference:
            raise ValueError(f"Adapter {pid} differs in rank, targets, dtype or length from the others")
        loss = float(result["validation_metrics"]["eval_loss"])
        if not math.isfinite(loss):
            raise ValueError(f"Adapter {pid} has a non-finite recorded validation loss")
        records[pid] = {"adapter": adapter, "eval_loss": loss, "adapter_sha256": result["adapter_sha256"]}
    return records, reference


def package_versions() -> dict:
    versions = {}
    for name in lora_train.PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


# --------------------------------------------------------------------------- scoring
class TorchScorer:
    """Base model with one LoRA slot whose weights are swapped per adapter and verified exactly."""

    def __init__(self, model: str, revision: str, dtype: str, device: str, template: Path):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if device == "cuda" and dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("This GPU lacks bfloat16; use an A100, L4 or H100 runtime")
        self.torch, self.device = torch, device
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(model, revision=revision, torch_dtype=getattr(torch, dtype),
                                                    attn_implementation="sdpa")
        base.config.use_cache = False
        base.to(device)
        self.model = PeftModel.from_pretrained(base, str(template), adapter_name=SLOT, is_trainable=False)
        self.model.eval()
        self.slots = {n: p for n, p in self.model.named_parameters() if f".{SLOT}." in n and ".lora_" in n}
        if not self.slots:
            raise RuntimeError("No LoRA parameters found in the scoring slot")
        mixed = device == "cuda" and dtype != "float32"
        # The Trainer's evaluation ran under bf16 autocast (accelerate mixed precision); match it.
        self.autocast = (lambda: torch.autocast(device_type="cuda", dtype=getattr(torch, dtype))) if mixed \
            else contextlib.nullcontext
        self.use_base = True
        self.hardware = torch.cuda.get_device_name(0) if device == "cuda" else platform.processor() or "cpu"

    def encode(self, row: dict, max_length: int) -> dict | None:
        return lora_train.encode_example(row, self.tokenizer, max_length)

    def activate(self, adapter: Path | None) -> None:
        if adapter is None:
            self.use_base = True
            return
        from safetensors.torch import load_file
        torch = self.torch
        state = load_file(str(Path(adapter) / "adapter_model.safetensors"))
        mapped = {}
        for key, tensor in state.items():
            name = re.sub(r"\.(lora_[AB])\.weight$", rf".\1.{SLOT}.weight", key)
            if name not in self.slots:
                raise ValueError(f"Unexpected adapter tensor {key} in {adapter}")
            mapped[name] = tensor
        if set(mapped) != set(self.slots):
            raise ValueError(f"Adapter {adapter} does not cover every LoRA parameter")
        with torch.no_grad():
            for name, tensor in mapped.items():
                param = self.slots[name]
                if tuple(param.shape) != tuple(tensor.shape):
                    raise ValueError(f"Shape mismatch for {name} in {adapter}")
                param.copy_(tensor.to(device=param.device, dtype=param.dtype))
        for name, tensor in mapped.items():
            if not torch.equal(self.slots[name].detach().cpu(), tensor.to(self.slots[name].dtype)):
                raise ValueError(f"Loaded LoRA weights differ from {adapter}")
        self.use_base = False

    def losses(self, encoded: list[dict]) -> list[float]:
        torch = self.torch
        values = []
        disabled = self.model.disable_adapter() if self.use_base else contextlib.nullcontext()
        with torch.inference_mode(), disabled:
            for item in encoded:
                ids = torch.tensor([item["input_ids"]], device=self.device)
                labels = torch.tensor([item["labels"]], device=self.device)
                with self.autocast():
                    loss = self.model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss
                value = float(loss.float())
                if not math.isfinite(value):
                    raise ValueError("Non-finite loss")
                values.append(value)
        return values


def score_person(pid: str, inputs: dict, records: dict, plan: dict, scorer, max_length: int) -> dict:
    bundle, splits = inputs["bundle"], inputs["splits"]
    val_rows = lora_data.read_jsonl(bundle / "personal" / pid / "validation.jsonl")
    train_rows = lora_data.read_jsonl(bundle / "personal" / pid / "train.jsonl")
    lora_train.validate_rows(train_rows, val_rows, inputs["manifest"], "personal", pid)
    qids = [str(r["qid"]) for r in val_rows]
    if set(qids) != set(splits[pid]["validation"]):
        raise ValueError(f"Held-out rows for {pid} differ from the registered question split")
    encoded = [scorer.encode(r, max_length) for r in val_rows]
    if any(e is None for e in encoded):
        raise ValueError(f"A held-out example for {pid} exceeds the training length limit")
    began = time.monotonic()
    scorer.activate(None)
    base = scorer.losses(encoded)
    scorer.activate(records[pid]["adapter"])
    own = scorer.losses(encoded)
    strangers = []
    for rank, stranger in enumerate(plan[pid]):
        clean = clean_qids(splits, pid, stranger)
        wanted = range(len(encoded)) if rank == 0 else [i for i, q in enumerate(qids) if q in set(clean)]
        losses = [None] * len(encoded)
        if wanted:
            scorer.activate(records[stranger]["adapter"])
            for i, value in zip(wanted, scorer.losses([encoded[i] for i in wanted])):
                losses[i] = value
        strangers.append({"pid": stranger, "registered": rank == 0, "clean_qids": clean, "losses": losses})
    examples = [{"qid": q, "answer_tokens": sum(1 for x in e["labels"] if x != -100), "base": b, "own": o}
                for q, e, b, o in zip(qids, encoded, base, own)]
    own_full = mean(own)
    return {"pid": pid, "examples": examples, "strangers": strangers,
            "recorded_eval_loss": records[pid]["eval_loss"], "own_full_loss": own_full,
            "integrity_abs_diff": abs(own_full - records[pid]["eval_loss"]),
            "hardware": scorer.hardware, "seconds": time.monotonic() - began, "scored_at": utcnow()}


# --------------------------------------------------------------------------- analysis
def person_metrics(row: dict) -> dict:
    ex = row["examples"]
    own, base = [e["own"] for e in ex], [e["base"] for e in ex]
    pairs, registered = [], None
    for stranger in row["strangers"]:
        clean = set(stranger["clean_qids"])
        for i, e in enumerate(ex):
            if e["qid"] in clean:
                value = stranger["losses"][i]
                if value is None:
                    raise ValueError(f"Missing clean loss for {row['pid']} under {stranger['pid']}")
                pairs.append((value, own[i], base[i]))
        if stranger["registered"]:
            registered = stranger
    if not pairs or registered is None:
        raise ValueError(f"No clean comparison or no registered donor for {row['pid']}")
    reg_clean = [registered["losses"][i] - own[i] for i, e in enumerate(ex) if e["qid"] in set(registered["clean_qids"])]
    return {
        "identity": mean(s - o for s, o, _ in pairs),
        "personal": mean(b - o for _, o, b in pairs),
        "generic": mean(b - s for s, _, b in pairs),
        "win_rate": mean(1.0 if o < s else 0.5 if o == s else 0.0 for s, o, _ in pairs),
        "registered_all": mean(registered["losses"][i] - own[i] for i in range(len(ex))),
        "registered_clean": mean(reg_clean) if reg_clean else None,
        "personal_all": mean(b - o for b, o in zip(base, own)),
        "clean_comparisons": len(pairs),
        "integrity_abs_diff": abs(mean(own) - row["recorded_eval_loss"]),
    }


def interval(draws) -> list[float]:
    from src import score_v6
    low, high = score_v6.ci95(draws)
    return [float(low), float(high)]


def reading(low: float, high: float, integrity_passed: bool) -> str:
    if not integrity_passed:
        return "not_interpretable"
    if low > 0:
        return "own_better"
    if high < 0:
        return "stranger_better"
    return "no_detectable_difference"


def summarize(rows: list[dict], identity: dict) -> dict:
    import numpy as np
    from src import score_v6

    metrics = [person_metrics(r) for r in rows]
    diffs = [m["integrity_abs_diff"] for m in metrics]
    integrity = {"tolerance": INTEGRITY_TOLERANCE, "max_abs_diff": max(diffs),
                 "median_abs_diff": statistics.median(diffs),
                 "n_failed": sum(d > INTEGRITY_TOLERANCE for d in diffs)}
    integrity["passed"] = integrity["n_failed"] == 0
    keys = ("identity", "personal", "generic", "win_rate", "registered_all", "personal_all")
    arrays = {k: np.array([m[k] for m in metrics], dtype=float) for k in keys}
    draws = score_v6.bootstrap_means(arrays)
    rho_draws = draws["identity"] / draws["personal"]
    reg = np.array([m["registered_clean"] for m in metrics if m["registered_clean"] is not None], dtype=float)
    reg_draws = score_v6.bootstrap_means({"registered_clean": reg})["registered_clean"]

    def block(key, label):
        return {"label": label, "mean": float(arrays[key].mean()), "ci95": interval(draws[key])}

    low, high = interval(draws["identity"])
    verdict = reading(low, high, integrity["passed"])
    comparisons = [m["clean_comparisons"] for m in metrics]
    return {
        "schema_version": SCHEMA_VERSION, "study": identity["study"], "model": identity["model"],
        "n_participants": len(rows), "units": "nats per answer token, averaged over examples",
        "integrity_gate": integrity,
        "primary": {**block("identity", "stranger minus own loss on questions neither adapter trained on "
                                        "(10 strangers pooled; > 0 means own fits better)"),
                    "reading": verdict, "reading_text": READINGS[verdict]},
        "secondary": {
            "personal_gap": block("personal", "base minus own loss, same clean examples"),
            "generic_gap": block("generic", "base minus stranger loss, same clean examples"),
            "rho_loss": {"label": "identity gap / personal gap (share of own adapter's gain that is personal)",
                         "mean": float(arrays["identity"].mean() / arrays["personal"].mean()),
                         "ci95": interval(rho_draws)},
            "win_rate": block("win_rate", "share of clean comparisons where own loss < stranger loss (chance 0.5)"),
            "registered_donor_clean": {"label": "registered donor only, its clean questions",
                                       "n_participants": int(len(reg)), "mean": float(reg.mean()),
                                       "ci95": interval(reg_draws)},
            "registered_donor_all": block("registered_all", "registered donor minus own on all 25 held-out "
                                                            "questions (tilted toward the stranger)"),
            "personal_gap_all": block("personal_all", "base minus own on all 25 held-out questions"),
        },
        "design": {"strangers_per_person": identity["n_strangers"], "stranger_seed": identity["stranger_seed"],
                   "clean_comparisons_per_person": {"min": min(comparisons), "median": statistics.median(comparisons),
                                                    "max": max(comparisons), "total": sum(comparisons)},
                   "bootstrap": identity["bootstrap"], "integrity_tolerance": INTEGRITY_TOLERANCE},
        "reading_rule": {k: v for k, v in READINGS.items()},
        "deviations": DEVIATIONS, "identity_sha256": lora_train.canonical_hash(identity),
        "created_at": utcnow(),
    }


# --------------------------------------------------------------------------- output
def prepare_output(output: Path, identity: dict) -> None:
    path = Path(output) / "identity.json"
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ValueError("Resume rejected: model, data, adapters, strangers, script or packages changed")
        return
    if Path(output).exists() and any(Path(output).iterdir()):
        raise ValueError("Output exists without an identity record; choose a fresh output")
    write_json(path, identity)


def load_people(output: Path, identity: dict) -> dict:
    expected, rows = set(identity["pids"]), {}
    marker = lora_train.canonical_hash(identity)
    folder = Path(output) / "people"
    if not folder.is_dir():
        return rows
    for path in sorted(folder.iterdir()):
        if path.name.endswith(".tmp"):
            continue
        row = json.loads(path.read_text())
        if path.name != f"{row.get('pid')}.json" or row["pid"] not in expected or row.get("identity_sha256") != marker:
            raise ValueError(f"Foreign or mismatched participant record: {path}")
        rows[row["pid"]] = row
    return rows


def run(args, scorer_factory=TorchScorer) -> dict | None:
    if args.summarize_only:
        identity = json.loads((args.output / "identity.json").read_text())
        rows = load_people(args.output, identity)
        if set(rows) != set(identity["pids"]):
            raise ValueError(f"Only {len(rows)}/{len(identity['pids'])} participants scored; nothing summarized")
        summary = summarize([rows[p] for p in identity["pids"]], identity)
        write_json(args.output / "summary.json", summary)
        print(json.dumps(summary, indent=2))
        return summary

    guard_location(args.output, args.campaign)
    inputs = load_inputs(args.campaign, args.model)
    records, shape = validate_adapters(inputs)
    pids, splits = inputs["pids"], inputs["splits"]
    plan = stranger_plan(pids, inputs["donor"], args.strangers)
    registered_clean = [len(clean_qids(splits, p, plan[p][0])) for p in pids]
    pooled = [sum(len(clean_qids(splits, p, s)) for s in plan[p]) for p in pids]
    print(f"Validated {len(records)} adapters for {args.model}; strangers per person: {args.strangers}", flush=True)
    print(f"Clean questions, registered donor: min {min(registered_clean)}, median "
          f"{statistics.median(registered_clean)}, max {max(registered_clean)}", flush=True)
    print(f"Clean (stranger, question) comparisons per person, pooled: min {min(pooled)}, median "
          f"{statistics.median(pooled)}, max {max(pooled)}", flush=True)
    if args.dry_run:
        return None

    from src import score_v6
    identity = {
        "schema_version": SCHEMA_VERSION, "study": STUDY, "model": args.model, "revision": inputs["revision"],
        "script_sha256": lora_data.hash_file(Path(__file__)), "final_protocol_sha256": inputs["protocol_sha256"],
        "bundle_sha256": inputs["protocol"]["bundle_sha256"], "pids": pids,
        "donor_map_sha256": lora_train.canonical_hash(inputs["donor"]), "strangers": plan,
        "n_strangers": args.strangers, "stranger_seed": STRANGER_SEED,
        "adapters_sha256": lora_train.canonical_hash({p: records[p]["adapter_sha256"] for p in pids}),
        "recorded_eval_loss": {p: records[p]["eval_loss"] for p in pids}, "dtype": shape["dtype"],
        "max_length": shape["max_length"], "device": args.device,
        "bootstrap": {"replicates": score_v6.N_BOOT, "seed": score_v6.BOOTSTRAP_SEED},
        "packages": package_versions(), "python": platform.python_version(),
    }
    prepare_output(args.output, identity)
    marker = lora_train.canonical_hash(identity)
    done = load_people(args.output, identity)
    todo = [p for p in pids if p not in done]
    if args.limit is not None:
        todo = todo[:args.limit]
    scorer = None
    began = time.monotonic()
    for count, pid in enumerate(todo, 1):
        if scorer is None:
            scorer = scorer_factory(args.model, inputs["revision"], shape["dtype"], args.device,
                                    records[pids[0]]["adapter"])
        row = score_person(pid, inputs, records, plan, scorer, shape["max_length"])
        row["identity_sha256"] = marker
        write_json(args.output / "people" / f"{pid}.json", row)
        done[pid] = row
        flag = "ok" if row["integrity_abs_diff"] <= INTEGRITY_TOLERANCE else "MISMATCH"
        print(f"[{len(done)}/{len(pids)}] {pid}: own loss {row['own_full_loss']:.4f} vs recorded "
              f"{row['recorded_eval_loss']:.4f} ({flag}); {row['seconds']:.1f}s", flush=True)
        write_json(args.output / "status.json", {"done": len(done), "expected": len(pids), "updated_at": utcnow(),
                                                 "hardware": row["hardware"],
                                                 "seconds_this_invocation": time.monotonic() - began})
    diffs = [r["integrity_abs_diff"] for r in done.values()]
    if diffs:
        print(f"Integrity gate so far: {sum(d > INTEGRITY_TOLERANCE for d in diffs)} of {len(diffs)} participants "
              f"outside {INTEGRITY_TOLERANCE}; max |diff| {max(diffs):.5f}", flush=True)
    if set(done) != set(pids):
        print(f"{len(done)}/{len(pids)} participants scored. Outcome withheld until all are scored.", flush=True)
        return None
    summary = summarize([done[p] for p in pids], identity)
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--campaign", type=Path, help="the final campaign folder (read only)")
    ap.add_argument("--model", help="registered model id, e.g. Qwen/Qwen3-0.6B")
    ap.add_argument("--output", type=Path, required=True, help="a folder outside the campaign")
    ap.add_argument("--strangers", type=int, default=N_STRANGERS, help="registered value is 10")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--limit", type=int, help="score at most this many more participants (smoke test)")
    ap.add_argument("--dry-run", action="store_true", help="validate inputs and adapters; load no model")
    ap.add_argument("--summarize-only", action="store_true", help="recompute summary.json from saved records")
    return ap


def main(argv: list[str] | None = None):
    ap = parser()
    args = ap.parse_args(argv)
    if not args.summarize_only and (args.campaign is None or args.model is None):
        ap.error("--campaign and --model are required unless --summarize-only")
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be positive")
    return run(args)


if __name__ == "__main__":
    main()

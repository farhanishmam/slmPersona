"""Inference harness. Config-driven, resumable, append-only.

    python -m src.run --variant persona_summary --backend vllm
    python -m src.run --variant persona_summary --backend mock --limit-personas 2   # plumbing smoke

Backends:
    vllm                GPU box (Linux): automatic prefix caching means each
                        persona's ~32K prefix is computed once across its ~90 items.
                        Requires recent vLLM with CUDA 12.8 wheels (Blackwell sm_120).
    transformers_cached transformers with manual persona-prefix KV caching —
                        same prefix-reuse idea as vllm, works on native Windows
                        (where vllm has no wheels). Preferred on the Windows GPU box.
    transformers        slow naive fallback / Mac smoke (cuda, mps or cpu)
    mock                no model; returns canned answers to test the pipeline

Each call appends one JSONL row to runs/{run_id}/raw.jsonl; on restart,
existing (pid, item_id) pairs are skipped. Never overwrites.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pathlib
import sys
import time

import pandas as pd
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src import prompts

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------


def _sdpa_priority():
    """Context manager preferring cuDNN SDPA. Default dispatch on Windows falls
    back to the fp32 math kernel for GQA decode with no mask (flash kernels are
    not compiled into Windows torch wheels, mem-efficient can't do enable_gqa,
    and cuDNN ranks below math) — measured ~100x slower per decode token at 35K
    context on the RTX 5070 Ti. Priority order fixes it; no-op where unavailable."""
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        return sdpa_kernel(
            [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION,
             SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
            set_priority=True,
        )
    except Exception:
        import contextlib

        return contextlib.nullcontext()


class MockBackend:
    def __init__(self, *_args, **_kw):
        pass

    def generate(self, batch: list[tuple[str, str]], max_tokens: int) -> list[str]:
        out = []
        for _system, user in batch:
            if "Answer 1:" in user:
                out.append("Answer 1: 1\nAnswer 2: 54")
            elif "single number" in user:
                out.append("50")
            else:
                out.append("2")
        return out


class VllmBackend:
    def __init__(self, model: str, max_model_len: int, gpu_memory_utilization: float):
        from vllm import LLM, SamplingParams

        self.llm = LLM(
            model=model,
            enable_prefix_caching=True,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        self.SamplingParams = SamplingParams

    def generate(self, batch: list[tuple[str, str]], max_tokens: int) -> list[str]:
        params = self.SamplingParams(temperature=0.0, max_tokens=max_tokens)
        messages = [
            [{"role": "system", "content": s}, {"role": "user", "content": u}] for s, u in batch
        ]
        outputs = self.llm.chat(messages, params, use_tqdm=False)
        return [o.outputs[0].text for o in outputs]


class TransformersBackend:
    def __init__(self, model: str, max_model_len: int, _gpu_mem: float):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model)
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=dtype).to(self.device)
        self.model.eval()

    def generate(self, batch: list[tuple[str, str]], max_tokens: int) -> list[str]:
        out = []
        for system, user in batch:
            enc = self.tok.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                add_generation_prompt=True,
                return_tensors="pt",
            )
            # transformers 4.x returns a tensor; 5.x returns a BatchEncoding
            ids = (enc if hasattr(enc, "shape") else enc["input_ids"]).to(self.device)
            with self.torch.no_grad(), _sdpa_priority():
                gen = self.model.generate(
                    ids, max_new_tokens=max_tokens, do_sample=False,
                    pad_token_id=self.tok.eos_token_id,
                )
            out.append(self.tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True))
        return out


class CachedTransformersBackend:
    """TransformersBackend + persona-prefix KV caching.

    The main loop already groups work by persona, so consecutive prompts share
    a long token prefix (system + header + persona, ~35K tok for persona_text).
    Before each call the KV cache is cropped to the longest common token prefix
    with the previous prompt and only the divergent suffix is prefilled.
    Under causal attention the prefix KVs are position-wise identical to a full
    prefill, so greedy outputs match the naive backend (this is the same
    equivalence vLLM's automatic prefix caching relies on).

    Prefill runs through the base decoder (no lm_head) in chunks: computing
    logits for a 35K-token prompt in one forward would need ~18 GB for the
    vocab projection alone. Chunking also keeps the SDPA attention buffers
    bounded — on this Windows box SDPA falls back to the math kernel for long
    sequences, and a single 35K-token prefill would materialize a 35K x 35K
    attention matrix (~112 GB); the naive backend OOMs on exactly that.
    """

    PREFILL_CHUNK = 1024

    def __init__(self, model: str, max_model_len: int, _gpu_mem: float):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model)
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=dtype).to(self.device)
        self.model.eval()
        self._cache = None
        self._cache_ids: list[int] = []

    def _prompt_ids(self, system: str, user: str) -> list[int]:
        enc = self.tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            add_generation_prompt=True,
        )
        # 4.x: list[int]; 5.x: BatchEncoding whose input_ids may be nested
        ids = enc["input_ids"] if hasattr(enc, "keys") else enc
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        ids = list(ids)
        if ids and isinstance(ids[0], (list, tuple)):
            ids = list(ids[0])
        return ids

    def _common_prefix_len(self, ids: list[int]) -> int:
        n = min(len(self._cache_ids), len(ids) - 1)  # always leave >=1 token to forward
        i = 0
        while i < n and self._cache_ids[i] == ids[i]:
            i += 1
        return i

    def _extend_cache(self, ids: list[int], upto: int) -> None:
        """Prefill the cache to cover ids[:upto], in chunks, without lm_head."""
        base = getattr(self.model, "model", self.model)
        pos = len(self._cache_ids)
        while pos < upto:
            chunk = ids[pos : min(pos + self.PREFILL_CHUNK, upto)]
            t = self.torch.tensor([chunk], device=self.device)
            with self.torch.no_grad(), _sdpa_priority():
                out = base(input_ids=t, past_key_values=self._cache, use_cache=True)
            self._cache = out.past_key_values
            pos += len(chunk)
            self._cache_ids = list(ids[:pos])

    def _crop_cache(self, keep: int) -> None:
        """Truncate the cache to its first `keep` tokens.

        transformers 5.x crop() semantics are tokens-to-remove (negative);
        positive values only work via a legacy branch removed in 5.18, so
        express the crop as a negative delta from the live cache length."""
        cur = self._cache.get_seq_length()
        if keep < cur:
            self._cache.crop(keep - cur)
        self._cache_ids = self._cache_ids[:keep]

    def generate(self, batch: list[tuple[str, str]], max_tokens: int) -> list[str]:
        from transformers import DynamicCache

        out = []
        for system, user in batch:
            ids = self._prompt_ids(system, user)
            keep = self._common_prefix_len(ids)
            if self._cache is None or keep == 0:
                # new persona: drop the old KV (and its VRAM) before re-prefilling
                self._cache = None
                if self.device == "cuda":
                    self.torch.cuda.empty_cache()
                self._cache = DynamicCache()
                self._cache_ids = []
            elif keep < len(self._cache_ids):
                self._crop_cache(keep)
            self._extend_cache(ids, len(ids) - 1)

            t = self.torch.tensor([ids], device=self.device)
            with self.torch.no_grad(), _sdpa_priority():
                gen = self.model.generate(
                    t,
                    attention_mask=self.torch.ones_like(t),
                    past_key_values=self._cache,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    pad_token_id=self.tok.eos_token_id,
                )
            out.append(self.tok.decode(gen[0, t.shape[1] :], skip_special_tokens=True))
            # the cache now also covers the generated tokens; roll it back to
            # the prompt-only prefix so the next item starts from clean state
            self._cache_ids = list(ids)  # cache covers >= the full prompt here
            self._crop_cache(len(ids) - 1)
        return out


BACKENDS = {
    "mock": MockBackend,
    "vllm": VllmBackend,
    "transformers": TransformersBackend,
    "transformers_cached": CachedTransformersBackend,
}


# ---------------------------------------------------------------------------


def build_worklist(variant: str, pids: list[int], limit_items: int | None) -> list[tuple[int, str]]:
    truth = pd.read_parquet(PROCESSED / "truth.parquet")
    answered = truth[truth.wave1_3.notna() & truth.pid.isin(pids)]
    work = []
    for pid in pids:
        item_ids = answered.loc[answered.pid == pid, "item_id"].tolist()
        if limit_items:
            item_ids = item_ids[:limit_items]
        work.extend((pid, iid) for iid in item_ids)
    return work


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["persona_text", "persona_summary"])
    ap.add_argument("--backend", default=None, help="vllm | transformers | mock (default from config)")
    ap.add_argument("--model", default=None, help="HF model id override")
    ap.add_argument("--pids", default=None, help="comma-separated pid override")
    ap.add_argument("--limit-personas", type=int, default=None)
    ap.add_argument("--limit-items", type=int, default=None)
    ap.add_argument("--run-suffix", default="", help="appended to run_id")
    ap.add_argument("--run-id", default=None, help="explicit run_id override (lets a resume keep its run_id across midnight)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    model = args.model or cfg["model"]["hf_id"]
    model_short = cfg["model"]["short"] if not args.model else model.split("/")[-1].lower()
    backend_name = args.backend or ("mock" if cfg.get("backend") == "auto" else cfg["backend"])
    max_tokens = cfg["decoding"]["max_new_tokens"]

    if args.pids:
        pids = [int(p) for p in args.pids.split(",")]
    else:
        pids = json.loads((PROCESSED / "pilot_pids.json").read_text())["pids"]
    if args.limit_personas:
        pids = pids[: args.limit_personas]

    date = datetime.date.today().strftime("%Y%m%d")
    run_id = args.run_id or f"{model_short}_{args.variant}_{date}{args.run_suffix}"
    run_dir = ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_path = run_dir / "raw.jsonl"

    done = set()
    if raw_path.exists():
        n_bad = 0
        with open(raw_path) as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    done.add((r["pid"], r["item_id"]))
                except json.JSONDecodeError:
                    n_bad += 1  # torn line from an interrupted write; its call is re-queried
        note = f" ({n_bad} malformed line(s) skipped; their calls will be re-run)" if n_bad else ""
        print(f"resuming: {len(done)} calls already in {raw_path.name}{note}")

    (run_dir / "run_config.json").write_text(
        json.dumps(
            {"run_id": run_id, "model": model, "variant": args.variant, "backend": backend_name,
             "max_new_tokens": max_tokens, "temperature": 0.0, "n_pids": len(pids),
             "elicitation": "per_question (deviation from Toubia block protocol)"},
            indent=2,
        )
    )

    personas = pd.read_parquet(PROCESSED / "personas.parquet").set_index("pid")
    items = pd.read_parquet(PROCESSED / "items.parquet").set_index("item_id", drop=False)
    work = [(p, i) for p, i in build_worklist(args.variant, pids, args.limit_items) if (p, i) not in done]
    print(f"run {run_id}: {len(pids)} personas, {len(work)} calls to do (backend={backend_name})")
    if not work:
        print("nothing to do.")
        return

    max_model_len = cfg.get("vllm", {}).get("max_model_len", 49152)
    gpu_mem = cfg.get("vllm", {}).get("gpu_memory_utilization", 0.90)
    backend = BACKENDS[backend_name](model, max_model_len, gpu_mem)

    # group by persona so vllm's prefix cache reuses the persona prefix
    by_pid: dict[int, list[str]] = {}
    for pid, iid in work:
        by_pid.setdefault(pid, []).append(iid)

    t_start = time.time()
    n_done = 0
    with open(raw_path, "a") as out:
        for k, (pid, item_ids) in enumerate(by_pid.items(), 1):
            persona = personas.at[pid, args.variant]
            batch = [prompts.render(persona, items.loc[iid]) for iid in item_ids]
            t0 = time.time()
            replies = backend.generate(batch, max_tokens)
            latency = (time.time() - t0) / max(len(batch), 1)
            for iid, (system, user), reply in zip(item_ids, batch, replies):
                out.write(
                    json.dumps(
                        {
                            "pid": pid,
                            "item_id": iid,
                            "variant": args.variant,
                            "model": model,
                            "prompt_hash": hashlib.sha256(user.encode()).hexdigest()[:16],
                            "raw_output": reply,
                            "latency_s": round(latency, 3),
                            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
                        }
                    )
                    + "\n"
                )
            out.flush()
            n_done += len(item_ids)
            rate = n_done / (time.time() - t_start)
            eta_min = (len(work) - n_done) / rate / 60 if rate > 0 else float("inf")
            print(f"[{k}/{len(by_pid)}] pid={pid} +{len(item_ids)} calls  ({n_done}/{len(work)}, {rate:.1f}/s, ETA {eta_min:.0f}m)")

    print(f"done: {n_done} calls -> {raw_path}")


if __name__ == "__main__":
    main()

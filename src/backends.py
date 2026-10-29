"""Model backends. One interface: generate(batch, max_tokens) -> list[Gen].

    vllm                GPU box (Linux): automatic prefix caching means each
                        persona's long prefix is computed once across its calls.
                        Requires recent vLLM with CUDA 12.8 wheels (Blackwell sm_120).
    transformers_cached transformers with manual persona-prefix KV caching —
                        same prefix-reuse idea as vllm, works on native Windows
                        (where vllm has no wheels). Preferred on the Windows GPU box.
    transformers        slow naive fallback / Mac smoke (cuda, mps or cpu)
    mock                no model; returns canned answers to test the pipeline

Every backend reports the prompt and completion token counts it actually saw,
so src/cost.py can price a run rather than guess at it.

Engine settings come from config.yaml (`vllm:`, `transformers:`,
`model_revisions:`) and default to Jay's team-standard environment: float16,
seed 0, chunked prefill + prefix caching, eager mode, 8,192 batched tokens,
max_num_seqs 32 (<=1.7B) / 16 (4B, 8B), 0.92 GPU memory, temperature 0,
Qwen3 thinking disabled.
"""

from __future__ import annotations

import re

from src.cost import Gen


def _sdpa_priority():
    """Context manager preferring cuDNN SDPA. Default dispatch on Windows falls
    back to the fp32 math kernel for GQA decode with no mask (flash kernels are
    not compiled into Windows torch wheels, mem-efficient can't do enable_gqa,
    and cuDNN ranks below math) — measured ~100x slower per decode token at 35K
    context on the RTX 5070 Ti. Priority order fixes it; no-op where unavailable."""
    try:
        import os

        from torch.nn.attention import SDPBackend, sdpa_kernel

        order = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION,
                 SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
        if os.environ.get("SDPA_NO_CUDNN"):
            # SageMaker DLCs: system libcudnn is ABI-incompatible with the
            # pip-installed torch — invoking cuDNN attention hard-aborts the
            # process (no traceback). Linux pip wheels ship flash kernels, so
            # dropping cuDNN costs nothing there.
            order = order[1:]
        return sdpa_kernel(order, set_priority=True)
    except Exception:
        import contextlib

        return contextlib.nullcontext()


class MockBackend:
    """Canned answers that satisfy every condition's answer contract, so the
    whole pipeline (including the CoT parser) can be smoke-tested off-GPU."""

    def __init__(self, *_args, **_kw):
        pass

    @staticmethod
    def _reply_v6(user: str) -> str | None:
        """Jay's per-question contract (src/prompts_v6.py), or None."""
        rows = re.search(r"There are (\d+) rows above\.", user)
        if rows:
            first = re.search(r"Allowed Response Options:\n1\. ([^\n]+)", user)
            return "\n".join(f"{i}. {first.group(1)}" for i in range(1, int(rows.group(1)) + 1))
        many = re.search(r"Return exactly (\d+) numeric values", user)
        if many:
            return "\n".join(["50"] * int(many.group(1)))
        if "Return exactly one numeric value" in user:
            return "50"
        if "Return only the exact text of the selected option" in user:
            return re.findall(r"\nOptions:\n1\. ([^\n]+)", user)[-1]
        return None

    def set_steering(self, *_a, **_kw):
        pass  # PSII plumbing no-op for smoke tests

    @staticmethod
    def _reply(user: str) -> str:
        v6 = MockBackend._reply_v6(user)
        if v6 is not None:
            return v6
        if "Write one observation per line" in user:
            return "- Mock observation one.\n- Mock observation two.\n- Mock observation three."
        if "Reply with exactly one of these words" in user:
            return "psychologist"
        cot = "Here are the questions:" in user
        if "Response 1:" in user or "Answer 1:" in user:
            body = "Step 1) ...\nStep 2) ...\nStep 3) ...\n" if cot else ""
            return body + ("Response 1: 1\nResponse 2: 54" if cot else "Answer 1: 1\nAnswer 2: 54")
        numeric = "single number" in user or "Response: <number>" in user
        if cot:
            return "Step 1) ...\nStep 2) ...\nStep 3) ...\nStep 4) ...\nResponse: " + ("50" if numeric else "2")
        return "50" if numeric else "2"

    def generate(self, batch: list[tuple[str, str]], max_tokens: int) -> list[Gen]:
        out = []
        for system, user in batch:
            text = self._reply(user)
            out.append(Gen(text, (len(system) + len(user)) // 4, len(text) // 4))
        return out


def _max_num_seqs(model: str, setting) -> int:
    if isinstance(setting, dict):
        return int(setting.get(model, setting.get("default", 16)))
    return int(setting)


class VllmBackend:
    def __init__(self, model: str, max_model_len: int, gpu_memory_utilization: float, revision=None, **engine):
        from vllm import LLM, SamplingParams

        kwargs = dict(
            model=model,
            tokenizer=model,
            revision=revision,
            tokenizer_revision=revision,
            dtype=engine.get("dtype", "float16"),
            enable_chunked_prefill=engine.get("enable_chunked_prefill", True),
            enable_prefix_caching=engine.get("enable_prefix_caching", True),
            max_num_batched_tokens=engine.get("max_num_batched_tokens", 8192),
            max_num_seqs=_max_num_seqs(model, engine.get("max_num_seqs", {"default": 16})),
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=engine.get("enforce_eager", True),
            seed=engine.get("seed", 0),
        )
        self.settings = {k: v for k, v in kwargs.items() if k not in ("model", "tokenizer")}
        try:
            self.llm = LLM(max_model_len=max_model_len, **kwargs)
        except ValueError as e:
            # config's max_model_len is sized for Llama (128K native); models
            # with a smaller native window (Qwen3: 40960) make vLLM refuse.
            # Fall back to the model's own maximum — fine for every condition
            # except persona_text on <41K-context models, which needs YaRN.
            if "max_model_len" not in str(e):
                raise
            print(f"vllm: requested max_model_len={max_model_len} exceeds the model's "
                  f"native window; retrying with the model default ({e})", flush=True)
            self.llm = LLM(**kwargs)
        self.SamplingParams = SamplingParams

    def generate(self, batch: list[tuple[str, str]], max_tokens: int) -> list[Gen]:
        params = self.SamplingParams(temperature=0.0, max_tokens=max_tokens)
        messages = [
            [{"role": "system", "content": s}, {"role": "user", "content": u}] for s, u in batch
        ]
        # enable_thinking=False: Qwen3 templates default to a <think> block that
        # would burn the whole token budget before the answer line; ignored by
        # templates without the flag (Llama). Older vLLMs lack the kwarg.
        try:
            outputs = self.llm.chat(messages, params, use_tqdm=False,
                                    chat_template_kwargs={"enable_thinking": False})
        except TypeError:
            outputs = self.llm.chat(messages, params, use_tqdm=False)
        return [
            Gen(o.outputs[0].text, len(o.prompt_token_ids or []), len(o.outputs[0].token_ids or []))
            for o in outputs
        ]


class TransformersBackend:
    def __init__(self, model: str, max_model_len: int, _gpu_mem: float, revision=None, dtype="float16", **_engine):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        torch_dtype = getattr(torch, dtype)  # Jay's HF hook path is float16 too
        self.settings = {"dtype": dtype, "revision": revision}
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch_dtype, revision=revision).to(self.device)
        self.model.eval()
        self._steer = None  # (per_layer, coef, noise_std, seed) set per persona

    def set_steering(self, per_layer, coef: float, noise_std: float, seed: int) -> None:
        """Arm PSII hidden-state injection for subsequent generate() calls
        (per_layer=None disarms). See src/psii.py."""
        self._steer = None if per_layer is None else (per_layer, coef, noise_std, seed)

    def _steer_ctx(self):
        if self._steer is None:
            import contextlib

            return contextlib.nullcontext()
        from src.psii import Steerer

        per_layer, coef, noise_std, seed = self._steer
        return Steerer(self.model, per_layer, coef, noise_std, seed)

    def generate(self, batch: list[tuple[str, str]], max_tokens: int) -> list[Gen]:
        out = []
        for system, user in batch:
            enc = self.tok.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                add_generation_prompt=True,
                return_tensors="pt",
                enable_thinking=False,  # no-op for templates without the flag
            )
            # transformers 4.x returns a tensor; 5.x returns a BatchEncoding
            ids = (enc if hasattr(enc, "shape") else enc["input_ids"]).to(self.device)
            with self.torch.no_grad(), _sdpa_priority(), self._steer_ctx():
                gen = self.model.generate(
                    ids, max_new_tokens=max_tokens, do_sample=False,
                    pad_token_id=self.tok.eos_token_id,
                )
            text = self.tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
            out.append(Gen(text, int(ids.shape[1]), int(gen.shape[1] - ids.shape[1])))
        return out


class CachedTransformersBackend:
    """TransformersBackend + persona-prefix KV caching.

    The main loop groups work so consecutive prompts share a long token prefix
    (system + header + persona + expert notes). Before each call the KV cache is
    cropped to the longest common token prefix with the previous prompt and only
    the divergent suffix is prefilled. Under causal attention the prefix KVs are
    position-wise identical to a full prefill, so greedy outputs match the naive
    backend (this is the same equivalence vLLM's automatic prefix caching relies on).

    Prefill runs through the base decoder (no lm_head) in chunks: computing
    logits for a 35K-token prompt in one forward would need ~18 GB for the
    vocab projection alone. Chunking also keeps the SDPA attention buffers
    bounded — on this Windows box SDPA falls back to the math kernel for long
    sequences, and a single 35K-token prefill would materialize a 35K x 35K
    attention matrix (~112 GB); the naive backend OOMs on exactly that.
    """

    PREFILL_CHUNK = 1024

    def __init__(self, model: str, max_model_len: int, _gpu_mem: float, revision=None, dtype="float16", **_engine):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        torch_dtype = getattr(torch, dtype)  # Jay's HF hook path is float16 too
        self.settings = {"dtype": dtype, "revision": revision}
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch_dtype, revision=revision).to(self.device)
        self.model.eval()
        self._cache = None
        self._cache_ids: list[int] = []

    def _prompt_ids(self, system: str, user: str) -> list[int]:
        enc = self.tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            add_generation_prompt=True,
            enable_thinking=False,  # no-op for templates without the flag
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

    def generate(self, batch: list[tuple[str, str]], max_tokens: int) -> list[Gen]:
        from transformers import DynamicCache

        out = []
        for system, user in batch:
            ids = self._prompt_ids(system, user)
            keep = self._common_prefix_len(ids)
            if self._cache is None or keep == 0:
                # new prefix: drop the old KV (and its VRAM) before re-prefilling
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
            text = self.tok.decode(gen[0, t.shape[1] :], skip_special_tokens=True)
            out.append(Gen(text, len(ids), int(gen.shape[1] - t.shape[1])))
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


def build(name: str, model: str, max_model_len: int, gpu_mem: float, **engine):
    """`engine`: revision plus the backend's settings from config.yaml."""
    if name not in BACKENDS:
        raise KeyError(f"unknown backend {name!r}; known: {sorted(BACKENDS)}")
    return BACKENDS[name](model, max_model_len, gpu_mem, **engine)

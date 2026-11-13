"""Verify CachedTransformersBackend against the naive TransformersBackend.

Runs the same real persona x item prompts through both backends (grouped by
persona, like src.run does) and requires the outputs to match. Greedy decoding
makes this a strong check: the cached path re-uses prefix KVs, so any
bookkeeping bug (wrong crop, off-by-one, stale cache across personas) shows up
as divergent text.

The naive backend cannot prefill a full ~35K-token persona_text prompt on this
GPU (SDPA math-kernel fallback would materialize a 35K x 35K attention matrix,
~112 GB), so the text variant is verified two ways:
  1. naive-vs-cached on personas truncated to ~3K tokens (identical code path,
     feasible length for the naive reference);
  2. full-length chunk-size self-consistency (PREFILL_CHUNK 1024 vs 2048 must
     produce identical outputs on the same 35K-token prompts).

Usage:
    python scripts/runtime/verify_cached_backend.py                       # summary variant only
    python scripts/runtime/verify_cached_backend.py --include-text        # + both text checks
    python scripts/runtime/verify_cached_backend.py --model <hf_id>
"""

from __future__ import annotations

import argparse
import gc
import json
import pathlib
import sys

import pandas as pd
import yaml

sys.path.insert(0, str(next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())))
from src import prompts
from src.run import CachedTransformersBackend, TransformersBackend

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
PROCESSED = ROOT / "data" / "processed"


def build_calls(
    variant: str, n_pids: int, n_items: int, persona_chars: int | None = None
) -> list[tuple[int, str, tuple[str, str]]]:
    personas = pd.read_parquet(PROCESSED / "personas.parquet").set_index("pid")
    items = pd.read_parquet(PROCESSED / "items.parquet").set_index("item_id", drop=False)
    truth = pd.read_parquet(PROCESSED / "truth.parquet")
    pids = json.loads((PROCESSED / "pilot_pids.json").read_text())["pids"][:n_pids]

    calls = []
    for pid in pids:
        answered = truth[(truth.pid == pid) & truth.wave1_3.notna()]["item_id"].tolist()
        # mix item kinds: take from both ends of the list (anchors sit mid-list)
        chosen = answered[: n_items // 2] + answered[-(n_items - n_items // 2):]
        persona = personas.at[pid, variant]
        if persona_chars:
            persona = persona[:persona_chars]
        for iid in chosen:
            calls.append((pid, iid, prompts.render(persona, items.loc[iid])))
    return calls


def free_cuda() -> None:
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def run_backend(backend_cls, model: str, calls, max_tokens: int, chunk: int | None = None) -> list[str]:
    backend = backend_cls(model, 49152, 0.9)
    if chunk is not None:
        backend.PREFILL_CHUNK = chunk
    outs = []
    # group by persona in call order, mirroring src.run's main loop
    by_pid: dict[int, list[tuple[str, str]]] = {}
    for pid, _iid, msg in calls:
        by_pid.setdefault(pid, []).append(msg)
    for pid, batch in by_pid.items():
        outs.extend(backend.generate(batch, max_tokens))
    del backend
    free_cuda()
    return outs


def compare(calls, a: list[str], b: list[str], label_a: str, label_b: str) -> int:
    failures = 0
    for (pid, iid, _msg), x, y in zip(calls, a, b):
        if x == y:
            print(f"  match  pid={pid} {iid}: {x[:60]!r}")
        else:
            failures += 1
            print(f"  MISMATCH pid={pid} {iid}:\n    {label_a}={x!r}\n    {label_b}={y!r}")
    return failures


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--pids", type=int, default=2)
    ap.add_argument("--items", type=int, default=6)
    ap.add_argument("--include-text", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    model = args.model or cfg["model"]["hf_id"]
    max_tokens = cfg["decoding"]["max_new_tokens"]
    failures = 0

    calls = build_calls("persona_summary", args.pids, args.items)
    print(f"[persona_summary naive-vs-cached] {len(calls)} calls")
    cached = run_backend(CachedTransformersBackend, model, calls, max_tokens)
    naive = run_backend(TransformersBackend, model, calls, max_tokens)
    failures += compare(calls, cached, naive, "cached", "naive")

    if args.include_text:
        calls = build_calls("persona_text", 1, 3, persona_chars=12000)
        print(f"[persona_text truncated naive-vs-cached] {len(calls)} calls")
        cached = run_backend(CachedTransformersBackend, model, calls, max_tokens)
        naive = run_backend(TransformersBackend, model, calls, max_tokens)
        failures += compare(calls, cached, naive, "cached", "naive")

        calls = build_calls("persona_text", 1, 3)
        print(f"[persona_text full chunk-consistency 1024 vs 2048] {len(calls)} calls")
        c1024 = run_backend(CachedTransformersBackend, model, calls, max_tokens, chunk=1024)
        c2048 = run_backend(CachedTransformersBackend, model, calls, max_tokens, chunk=2048)
        failures += compare(calls, c1024, c2048, "chunk1024", "chunk2048")

    print("\nVERIFY " + ("PASSED — cached backend verified." if failures == 0 else f"FAILED — {failures} mismatches."))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

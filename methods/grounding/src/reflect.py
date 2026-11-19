"""Expert reflection — stage 1 of rich self-report grounding.

Park et al. (arXiv:2411.10109) generate four sets of reflections per person,
each written in the persona of a different social scientist, and store them in
the agent's memory. We do the same, once per (model, persona source, person),
and cache them on disk: the four sets are reused by every condition and every
item, so a 2,058-person study pays 4 generations per person, not 4 per answer.

    python -m src.reflect --source persona_summary --backend vllm [--limit-personas N]

Cache layout (append-only, never overwritten):

    reflections/{model_short}__{source}/{pid}.json   -> {expert: notes}

The persona is placed before the expert instruction so all four calls for a
person share a token prefix; with prefix caching the persona is prefilled once.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import pandas as pd
import yaml

sys.path.insert(0, str(next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())))
from src import backends, prompts
from src.conditions import EXPERTS
from src.cost import CostLedger

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
PROCESSED = ROOT / "data" / "processed"
REFLECTIONS = ROOT / "reflections"


def cache_dir(model_short: str, source: str) -> pathlib.Path:
    return REFLECTIONS / f"{model_short}__{source}"


def load(model_short: str, source: str, pid: int) -> dict[str, str] | None:
    path = cache_dir(model_short, source) / f"{pid}.json"
    if not path.exists():
        return None
    try:
        notes = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None  # torn write; regenerate
    return notes if all(e in notes for e in EXPERTS) else None


def _save(model_short: str, source: str, pid: int, notes: dict[str, str]) -> None:
    d = cache_dir(model_short, source)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f"{pid}.json.tmp"
    tmp.write_text(json.dumps(notes, indent=1))
    tmp.replace(d / f"{pid}.json")  # atomic: a killed run never leaves a half file


def ensure(pids, personas: pd.DataFrame, model_short: str, source: str, backend,
           ledger: CostLedger, max_tokens: int, verbose: bool = True) -> int:
    """Generate any missing reflections. Returns the number of calls made."""
    todo = [p for p in pids if load(model_short, source, p) is None]
    if verbose:
        print(f"reflections: {len(pids) - len(todo)} cached, {len(todo)} to generate "
              f"({len(todo) * len(EXPERTS)} calls)")
    n_calls = 0
    for k, pid in enumerate(todo, 1):
        persona = personas.at[pid, source]
        batch = [prompts.render_reflect(persona, e) for e in EXPERTS]
        t0 = time.time()
        gens = backend.generate(batch, max_tokens)
        ledger.add("reflect", gens, time.time() - t0)
        _save(model_short, source, pid, {e: g.text.strip() for e, g in zip(EXPERTS, gens)})
        n_calls += len(gens)
        if verbose:
            print(f"  [{k}/{len(todo)}] pid={pid} +{len(gens)} reflection calls")
    return n_calls


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="persona_summary", choices=["persona_summary", "wave1_3_persona_text"])
    ap.add_argument("--backend", default="mock")
    ap.add_argument("--model", default=None)
    ap.add_argument("--pids", default=None)
    ap.add_argument("--limit-personas", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    model = args.model or cfg["model"]["hf_id"]
    model_short = cfg["model"]["short"] if not args.model else model.split("/")[-1].lower()
    if args.backend == "mock":
        model_short = f"mock-{model_short}"  # mock output must never poison real caches
    max_tokens = cfg.get("grounding", {}).get("reflect_max_new_tokens", 640)

    if args.pids:
        pids = [int(p) for p in args.pids.split(",")]
    else:
        pids = json.loads((PROCESSED / "pilot_pids.json").read_text())["pids"]
    if args.limit_personas:
        pids = pids[: args.limit_personas]

    personas = pd.read_parquet(PROCESSED / "personas.parquet").set_index("pid")
    backend = backends.build(
        args.backend, model,
        cfg.get("vllm", {}).get("max_model_len", 49152),
        cfg.get("vllm", {}).get("gpu_memory_utilization", 0.90),
    )
    ledger = CostLedger(cache_dir(model_short, args.source), cfg.get("cost"))
    ensure(pids, personas, model_short, args.source, backend, ledger, max_tokens)
    print(json.dumps(ledger.write_summary(len(pids)), indent=2))


if __name__ == "__main__":
    main()

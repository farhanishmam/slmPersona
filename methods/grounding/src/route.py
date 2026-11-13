"""Expert routing — stage 2 of rich self-report grounding.

Park et al. classify, per question, which of the four experts would best answer
it, then retrieve only that expert's reflections. The classification depends on
the question alone, never on the person, so the whole study costs 122 calls —
one per scored item — rather than 122 per persona. That single fact is what
makes the architecture affordable at N=2,058.

    python -m src.route --backend vllm

Cache: routing/{model_short}.json -> {item_id: expert}. Append-only.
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
ROUTING = ROOT / "routing"

# Substring probes for a reply that names the expert without matching the label
# contract exactly ("the behavioral economist", "Psychologist.", ...).
_PROBES = {
    "psycholog": "psychologist",
    "econom": "behavioral_economist",
    "politic": "political_scientist",
    "demograph": "demographer",
}

# Deterministic fallback when the reply names no expert at all. Every scored
# item is a heuristics-and-biases task, so the behavioral economist is the
# principled default; the fallback rate is reported so it never hides.
FALLBACK = "behavioral_economist"


def parse_expert(raw: str) -> tuple[str, bool]:
    """-> (expert, used_fallback)."""
    text = (raw or "").strip().lower()
    for expert in EXPERTS:  # exact label first
        if text.startswith(expert) or text == expert.replace("_", " "):
            return expert, False
    for probe, expert in _PROBES.items():
        if probe in text:
            return expert, False
    return FALLBACK, True


def routing_path(model_short: str) -> pathlib.Path:
    return ROUTING / f"{model_short}.json"


def load(model_short: str) -> dict[str, str]:
    path = routing_path(model_short)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}


def ensure(items: pd.DataFrame, model_short: str, backend, ledger: CostLedger,
           max_tokens: int = 8, verbose: bool = True) -> dict[str, str]:
    """Classify any items not already routed. Returns the full routing map."""
    table = load(model_short)
    todo = [r for r in items.itertuples() if r.item_id not in table]
    if verbose:
        print(f"routing: {len(items) - len(todo)} cached, {len(todo)} to classify")
    n_fallback = 0
    for r in todo:
        t0 = time.time()
        gens = backend.generate([prompts.render_route(r)], max_tokens)
        ledger.add("route", gens, time.time() - t0)
        expert, fell_back = parse_expert(gens[0].text)
        n_fallback += fell_back
        table[r.item_id] = expert
    if todo:
        ROUTING.mkdir(parents=True, exist_ok=True)
        routing_path(model_short).write_text(json.dumps(table, indent=1, sort_keys=True))
        if verbose and n_fallback:
            print(f"routing: {n_fallback}/{len(todo)} replies named no expert -> {FALLBACK}")
    if verbose:
        dist = pd.Series(list(table.values())).value_counts().to_dict()
        print(f"routing distribution: {dist}")
    return table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="mock")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    model = args.model or cfg["model"]["hf_id"]
    model_short = cfg["model"]["short"] if not args.model else model.split("/")[-1].lower()
    if args.backend == "mock":
        model_short = f"mock-{model_short}"  # mock output must never poison real caches

    items = pd.read_parquet(PROCESSED / "items.parquet")
    backend = backends.build(
        args.backend, model,
        cfg.get("vllm", {}).get("max_model_len", 49152),
        cfg.get("vllm", {}).get("gpu_memory_utilization", 0.90),
    )
    ledger = CostLedger(ROUTING, cfg.get("cost"))
    ensure(items, model_short, backend, ledger)
    print(json.dumps(ledger.write_summary(), indent=2))


if __name__ == "__main__":
    main()

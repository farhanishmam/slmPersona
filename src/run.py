"""Inference harness. Config-driven, resumable, append-only.

    python -m src.run --condition persona_summary_zero_shot --backend vllm
    python -m src.run --condition rich_self_report_grounding_summary --backend vllm
    python -m src.run --variant persona_summary --backend mock --limit-personas 2   # legacy alias

Conditions are defined in src/conditions.py. For grounded conditions the
harness runs the full Park et al. pipeline in dependency order:

    1. reflect  four expert reflections per persona (cached in reflections/,
                shared across runs — generated here if missing)
    2. route    one expert per item (cached in routing/, 122 calls total)
    3. predict  grounded chain-of-thought answers, one call per persona x item

Each predict call appends one JSONL row to runs/{run_id}/raw.jsonl; on restart,
existing (pid, item_id) pairs are skipped. Never overwrites. Every model call
in all three stages lands in runs/{run_id}/cost.jsonl (see src/cost.py) and is
rolled up into runs/{run_id}/cost.json at the end of the run.

Work is ordered persona-first, and within a persona the grounded prompt puts
the persona, then the routed expert's notes, then the question — so vllm's
prefix cache (or the manual transformers_cached backend) re-uses the persona
prefill across all of that persona's items, and re-uses persona+notes across
consecutive items routed to the same expert (the worklist sorts by expert
within persona for exactly this reason).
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
from src import backends, conditions, prompts, reflect, route
from src.cost import CostLedger

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def build_worklist(pids: list[int], limit_items: int | None) -> list[tuple[int, str]]:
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
    ap.add_argument("--condition", default=None,
                    help="condition name from src/conditions.py")
    ap.add_argument("--variant", default=None,
                    help="legacy alias for --condition (persona_text | persona_summary)")
    ap.add_argument("--backend", default=None, help="vllm | transformers | transformers_cached | mock")
    ap.add_argument("--model", default=None, help="HF model id override")
    ap.add_argument("--pids", default=None, help="comma-separated pid override")
    ap.add_argument("--personas", default="pilot", choices=["pilot", "all"],
                    help="pilot = the 100-person pre-registered sample (default); all = full N=2058")
    ap.add_argument("--limit-personas", type=int, default=None)
    ap.add_argument("--limit-items", type=int, default=None)
    ap.add_argument("--run-suffix", default="", help="appended to run_id")
    ap.add_argument("--run-id", default=None, help="explicit run_id override (lets a resume keep its run_id across midnight)")
    args = ap.parse_args()

    if not args.condition and not args.variant:
        ap.error("one of --condition / --variant is required")
    cond = conditions.get(args.condition or args.variant)

    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    model = args.model or cfg["model"]["hf_id"]
    model_short = cfg["model"]["short"] if not args.model else model.split("/")[-1].lower()
    backend_name = args.backend or ("mock" if cfg.get("backend") == "auto" else cfg["backend"])
    if backend_name == "mock":
        model_short = f"mock-{model_short}"  # mock output must never poison real caches
    gcfg = cfg.get("grounding", {})

    if args.pids:
        pids = [int(p) for p in args.pids.split(",")]
    elif args.personas == "all":
        pids = sorted(pd.read_parquet(PROCESSED / "personas.parquet", columns=["pid"])["pid"].tolist())
    else:
        pids = json.loads((PROCESSED / "pilot_pids.json").read_text())["pids"]
    if args.limit_personas:
        pids = pids[: args.limit_personas]

    date = datetime.date.today().strftime("%Y%m%d")
    run_id = args.run_id or f"{model_short}_{cond.name}_{date}{args.run_suffix}"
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
            {"run_id": run_id, "model": model, "condition": cond.name,
             "variant": cond.persona_source, "backend": backend_name,
             "max_new_tokens": cond.max_new_tokens, "temperature": 0.0, "n_pids": len(pids),
             "reflections": cond.reflections, "cot": cond.cot,
             "elicitation": "per_question (deviation from Toubia block protocol)"},
            indent=2,
        )
    )

    personas = pd.read_parquet(PROCESSED / "personas.parquet").set_index("pid")
    items = pd.read_parquet(PROCESSED / "items.parquet").set_index("item_id", drop=False)
    work = [(p, i) for p, i in build_worklist(pids, args.limit_items) if (p, i) not in done]
    print(f"run {run_id}: condition={cond.name}, {len(pids)} personas, "
          f"{len(work)} predict calls to do (backend={backend_name})")

    max_model_len = cfg.get("vllm", {}).get("max_model_len", 49152)
    gpu_mem = cfg.get("vllm", {}).get("gpu_memory_utilization", 0.90)
    backend = backends.build(backend_name, model, max_model_len, gpu_mem)
    ledger = CostLedger(run_dir, cfg.get("cost"))

    # -- stages 1+2: reflections and routing (grounded conditions only) -----
    notes_by_pid: dict[int, dict[str, str]] = {}
    routing: dict[str, str] = {}
    if cond.reflections:
        reflect.ensure(pids, personas, model_short, cond.persona_source, backend, ledger,
                       gcfg.get("reflect_max_new_tokens", 640))
        notes_by_pid = {p: reflect.load(model_short, cond.persona_source, p) for p in pids}
        routing = route.ensure(items, model_short, backend, ledger,
                               gcfg.get("route_max_new_tokens", 8))

    if not work:
        ledger.write_summary(len(pids))
        print("nothing to do.")
        return

    # -- stage 3: predictions ----------------------------------------------
    # group by persona; within a persona sort by routed expert so consecutive
    # calls share the persona+notes prefix, then by worklist order for stability
    by_pid: dict[int, list[str]] = {}
    for pid, iid in work:
        by_pid.setdefault(pid, []).append(iid)
    if cond.reflections:
        for pid, iids in by_pid.items():
            order = {iid: k for k, iid in enumerate(iids)}
            iids.sort(key=lambda i: (routing.get(i, route.FALLBACK), order[i]))

    t_start = time.time()
    n_done = 0
    with open(raw_path, "a") as out:
        for k, (pid, item_ids) in enumerate(by_pid.items(), 1):
            persona = personas.at[pid, cond.persona_source] if cond.needs_persona else None
            batch, experts = [], []
            for iid in item_ids:
                expert = routing.get(iid, route.FALLBACK) if cond.reflections else None
                notes = notes_by_pid.get(pid, {}).get(expert) if cond.reflections else None
                batch.append(prompts.render_for_condition(cond, persona, items.loc[iid], notes, expert))
                experts.append(expert)
            t0 = time.time()
            gens = backend.generate(batch, cond.max_new_tokens)
            batch_s = time.time() - t0
            ledger.add("predict", gens, batch_s)
            latency = batch_s / max(len(batch), 1)
            for iid, (system, user), gen, expert in zip(item_ids, batch, gens, experts):
                row = {
                    "pid": pid,
                    "item_id": iid,
                    "condition": cond.name,
                    "variant": cond.persona_source,
                    "model": model,
                    "prompt_hash": hashlib.sha256(user.encode()).hexdigest()[:16],
                    "raw_output": gen.text,
                    "prompt_tokens": gen.prompt_tokens,
                    "completion_tokens": gen.completion_tokens,
                    "latency_s": round(latency, 3),
                    "ts": datetime.datetime.now().isoformat(timespec="seconds"),
                }
                if expert:
                    row["expert"] = expert
                out.write(json.dumps(row) + "\n")
            out.flush()
            n_done += len(item_ids)
            rate = n_done / (time.time() - t_start)
            eta_min = (len(work) - n_done) / rate / 60 if rate > 0 else float("inf")
            print(f"[{k}/{len(by_pid)}] pid={pid} +{len(item_ids)} calls  ({n_done}/{len(work)}, {rate:.1f}/s, ETA {eta_min:.0f}m)")

    cost = ledger.write_summary(len(pids))
    tot = cost["total"]
    usd = f", ${tot['usd']:.2f}" if tot.get("usd") is not None else ""
    print(f"done: {n_done} calls -> {raw_path}")
    print(f"cost: {tot['calls']} calls, {tot['prompt_tokens']:,} in / {tot['completion_tokens']:,} out tok, "
          f"{tot['gpu_hours']} GPU-h{usd}  (full breakdown: runs/{run_id}/cost.json)")


if __name__ == "__main__":
    main()

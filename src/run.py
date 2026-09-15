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
import os
import pathlib
import signal
import importlib.metadata
import sys
import time

import pandas as pd
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src import backends, conditions, prompts, reflect, route
from src.cost import CostLedger
from src.durable import DurableResults, should_stop

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def build_worklist(pids: list[int], limit_items: int | None,
                   item_ids: set[str] | None = None) -> list[tuple[int, str]]:
    truth = pd.read_parquet(PROCESSED / "truth.parquet")
    answered = truth[truth.wave1_3.notna() & truth.pid.isin(pids)]
    if item_ids is not None:
        answered = answered[answered.item_id.isin(item_ids)]
    work = []
    for pid in pids:
        item_ids = answered.loc[answered.pid == pid, "item_id"].tolist()
        if limit_items:
            item_ids = item_ids[:limit_items]
        work.extend((pid, iid) for iid in item_ids)
    return work


def main() -> None:
    stop_requested = False
    def request_stop(*_args):
        nonlocal stop_requested
        stop_requested = True
    signal.signal(signal.SIGTERM, request_stop)
    deadline = float(os.environ["RUN_DEADLINE_EPOCH"]) if os.environ.get("RUN_DEADLINE_EPOCH") else None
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
    ap.add_argument("--item-ids-file", help="JSON list of exact item IDs to rerun")
    ap.add_argument("--fresh-routing", action="store_true",
                    help="Use a run-local routing cache for changed questions")
    ap.add_argument("--require-cached-reflections", action="store_true",
                    help="Fail before loading the GPU model if any reflections are missing")
    ap.add_argument("--reflection-cache-dir", help="Use an isolated, recovered reflection cache")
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
    if args.reflection_cache_dir:
        reflect.REFLECTIONS = pathlib.Path(args.reflection_cache_dir).resolve()

    if args.pids:
        pids = [int(p) for p in args.pids.split(",")]
    elif args.personas == "all":
        pids = sorted(pd.read_parquet(PROCESSED / "personas.parquet", columns=["pid"])["pid"].tolist())
    else:
        pids = json.loads((PROCESSED / "pilot_pids.json").read_text())["pids"]
    if args.limit_personas:
        pids = pids[: args.limit_personas]

    selected = None
    if args.item_ids_file:
        selected = json.loads(pathlib.Path(args.item_ids_file).read_text())
        if not isinstance(selected, list) or not selected or not all(isinstance(i, str) for i in selected):
            ap.error("--item-ids-file must contain a nonempty JSON list of item IDs")
        if len(set(selected)) != len(selected):
            ap.error("--item-ids-file contains duplicate IDs")
    if args.require_cached_reflections and cond.reflections:
        missing = [p for p in pids if reflect.load(model_short, cond.persona_source, p) is None]
        if missing:
            raise SystemExit(f"Missing cached reflections for {len(missing)} personas; refusing GPU work")

    date = datetime.date.today().strftime("%Y%m%d")
    scope = "_all" if (not args.pids and args.personas == "all") else ""
    run_id = args.run_id or f"{model_short}_{cond.name}_{date}{scope}{args.run_suffix}"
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
             "elicitation": "per_question (deviation from Toubia block protocol)",
             "selected_item_ids": selected, "fresh_routing": args.fresh_routing,
             "psii": cfg.get("psii") if cond.psii else None,
             "durable_results_s3_uri": os.environ.get("DURABLE_RESULTS_S3_URI"),
             "deadline_epoch": deadline,
             "package_versions": {name: importlib.metadata.version(name) for name in
                                  ("torch", "transformers", "pandas")
                                  if importlib.util.find_spec(name) is not None}},
            indent=2,
        )
    )
    durable = DurableResults(run_dir)
    durable.save_config()

    personas = pd.read_parquet(PROCESSED / "personas.parquet").set_index("pid")
    items = pd.read_parquet(PROCESSED / "items.parquet").set_index("item_id", drop=False)
    if selected is not None:
        unknown = set(selected) - set(items.index)
        if unknown:
            raise SystemExit(f"Unknown selected item IDs: {sorted(unknown)}")
        items = items.loc[selected]
    # Validate the actual payloads before paying to initialise the GPU model.
    for item in items.itertuples():
        prompts.question_payload(item)
    work = [(p, i) for p, i in build_worklist(pids, args.limit_items,
                                           set(selected) if selected is not None else None)
            if (p, i) not in done]
    print(f"run {run_id}: condition={cond.name}, {len(pids)} personas, "
          f"{len(work)} predict calls to do (backend={backend_name})")

    if cond.psii and backend_name not in ("transformers", "mock"):
        raise SystemExit(f"condition {cond.name} injects hidden states via forward hooks; "
                         f"use --backend transformers (vllm has no hooks, and transformers_cached's "
                         f"chunked prefill breaks the prompt-once injection semantics)")

    max_model_len = cfg.get("vllm", {}).get("max_model_len", 49152)
    gpu_mem = cfg.get("vllm", {}).get("gpu_memory_utilization", 0.90)
    backend = backends.build(backend_name, model, max_model_len, gpu_mem)
    ledger = CostLedger(run_dir, cfg.get("cost"))

    # -- PSII / profile conditions: demographics + option labels -------------
    demo = demo_options = None
    if cond.profile:
        from src import psii as psii_mod

        demo = psii_mod.load_demographics()
        demo_options = psii_mod.load_attribute_options()
    psii_cfg = cfg.get("psii", {})
    psii_coef = psii_cfg.get("coef", 2.0)
    psii_noise = psii_cfg.get("noise_std", {}).get(model_short, psii_cfg.get("noise_std", {}).get("default", 0.3))
    psii_seed_base = psii_cfg.get("seed", 1042)

    # -- stages 1+2: reflections and routing (grounded conditions only) -----
    notes_by_pid: dict[int, dict[str, str]] = {}
    routing: dict[str, str] = {}
    if cond.reflections:
        reflect.ensure(pids, personas, model_short, cond.persona_source, backend, ledger,
                       gcfg.get("reflect_max_new_tokens", 640))
        notes_by_pid = {p: reflect.load(model_short, cond.persona_source, p) for p in pids}
        if args.fresh_routing:
            route.ROUTING = run_dir / "routing"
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
            if stop_requested or should_stop(deadline, time.time()):
                print("Stopping before the next respondent to preserve data within the budget", flush=True)
                break
            persona = personas.at[pid, cond.persona_source] if cond.needs_persona else None
            profile = psii_mod.render_profile(demo.loc[pid], demo_options) if cond.profile else None
            if cond.psii and backend_name != "mock":
                vectors = psii_mod.load_persona_steering(model_short, demo.loc[pid])
                backend.set_steering(psii_mod.sum_per_layer(vectors), psii_coef,
                                     psii_noise, psii_seed_base + pid)
            batch, experts = [], []
            for iid in item_ids:
                expert = routing.get(iid, route.FALLBACK) if cond.reflections else None
                notes = notes_by_pid.get(pid, {}).get(expert) if cond.reflections else None
                batch.append(prompts.render_for_condition(cond, persona, items.loc[iid], notes, expert,
                                                          profile=profile))
                experts.append(expert)
            t0 = time.time()
            gens = backend.generate(batch, cond.max_new_tokens)
            if len(gens) != len(batch):
                raise RuntimeError("Backend returned fewer outputs than requested; refusing to lose rows")
            batch_s = time.time() - t0
            ledger.add("predict", gens, batch_s)
            latency = batch_s / max(len(batch), 1)
            batch_rows = []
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
                batch_rows.append(row)
            out.flush()
            os.fsync(out.fileno())
            durable.save_batch(batch_rows, {
                "stage": "predict", "calls": len(gens), "seconds": batch_s,
                "prompt_tokens": sum(g.prompt_tokens for g in gens),
                "completion_tokens": sum(g.completion_tokens for g in gens),
            })
            n_done += len(item_ids)
            rate = n_done / (time.time() - t_start)
            eta_min = (len(work) - n_done) / rate / 60 if rate > 0 else float("inf")
            print(f"[{k}/{len(by_pid)}] pid={pid} +{len(item_ids)} calls  ({n_done}/{len(work)}, {rate:.1f}/s, ETA {eta_min:.0f}m)")

    cost = ledger.write_summary(len(pids))
    progress = {"run_id": run_id, "complete": n_done == len(work),
                "new_responses": n_done, "previous_responses": len(done),
                "expected_responses": len(done) + len(work),
                "stop_reason": None if n_done == len(work) else "budget_or_stop_signal"}
    (run_dir / "progress.json").write_text(json.dumps(progress, indent=2))
    durable.save_final(progress)
    tot = cost["total"]
    usd = f", ${tot['usd']:.2f}" if tot.get("usd") is not None else ""
    print(f"done: {n_done} calls -> {raw_path}")
    print(f"cost: {tot['calls']} calls, {tot['prompt_tokens']:,} in / {tot['completion_tokens']:,} out tok, "
          f"{tot['gpu_hours']} GPU-h{usd}  (full breakdown: runs/{run_id}/cost.json)")
    if not progress["complete"]:
        raise SystemExit(75)  # clean, recorded partial run; the entry point stops the ladder


if __name__ == "__main__":
    main()

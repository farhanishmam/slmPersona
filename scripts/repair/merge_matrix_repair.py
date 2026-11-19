"""Validate and combine corrected responses with untouched original responses.

Writes a new run; never edits either source. Run after fetching a completed
repair: python scripts/repair/merge_matrix_repair.py --original OLD --repair NEW
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT))
from src import conditions, prompts, reflect
from src.grade import grade_run


def read_rows(run_id):
    rows = {}
    with (ROOT / "runs" / run_id / "raw.jsonl").open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["pid"], row["item_id"])
            if key in rows:
                raise ValueError(f"Duplicate response {key} in {run_id}")
            rows[key] = row
    return rows


def merge(original_id, repair_id):
    old_dir, new_dir = (ROOT / "runs" / r for r in (original_id, repair_id))
    old_cfg, new_cfg = (json.loads((d / "run_config.json").read_text()) for d in (old_dir, new_dir))
    for k in ("model", "condition", "max_new_tokens", "temperature", "n_pids", "backend"):
        if old_cfg[k] != new_cfg[k]:
            raise ValueError(f"Incompatible {k}: {old_cfg[k]} vs {new_cfg[k]}")
    selected = set(json.loads((ROOT / "repair/item_ids.json").read_text()))
    old, new = read_rows(original_id), read_rows(repair_id)
    expected = {k for k in old if k[1] in selected}
    if set(new) != expected:
        raise ValueError(f"Incomplete repair: {len(expected - set(new))} missing, {len(set(new) - expected)} extra")
    personas = pd.read_parquet(ROOT / "data/processed/personas.parquet").set_index("pid")
    items = {r.item_id: r for r in pd.read_parquet(ROOT / "data/processed/items.parquet").itertuples()}
    cond = conditions.get(new_cfg["condition"])
    model_short = new_cfg["model"].split("/")[-1].lower()
    reflect.REFLECTIONS = ROOT / "repair/reflections"
    notes = {}
    profiles = {}
    if cond.profile:
        from src import psii
        demo, options = psii.load_demographics(), psii.load_attribute_options()
        profiles = {pid: psii.render_profile(row, options) for pid, row in demo.iterrows()}
    # Verify every retained prompt and every corrected prompt against the data
    # and original full-run reflections, not merely the number of rows.
    merged = {k: new[k] if k in expected else r for k, r in old.items()}
    for (pid, iid), row in merged.items():
        expert = row.get("expert")
        reflection = None
        if cond.reflections:
            if pid not in notes:
                notes[pid] = reflect.load(model_short, cond.persona_source, pid)
            reflection = notes[pid][expert]
        persona = personas.at[pid, cond.persona_source] if cond.needs_persona else None
        _, user = prompts.render_for_condition(cond, persona, items[iid], reflection, expert,
                                               profile=profiles.get(pid))
        if hashlib.sha256(user.encode()).hexdigest()[:16] != row["prompt_hash"]:
            raise ValueError(f"Prompt mismatch at {pid}/{iid}; refusing mixed run")
    out_id = repair_id + "_merged122"
    out = ROOT / "runs" / out_id
    out.mkdir(exist_ok=False)
    cfg = dict(old_cfg, run_id=out_id, repair_run_id=repair_id, original_run_id=original_id,
               corrected_item_ids=sorted(selected), retained_original_responses=len(old)-len(new),
               corrected_responses=len(new))
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2))
    with (out / "raw.jsonl").open("w") as f:
        for row in merged.values():
            f.write(json.dumps(row) + "\n")
    (out / "provenance.json").write_text(json.dumps({
        "original_run": original_id, "repair_run": repair_id,
        "original_raw_sha256": hashlib.sha256((old_dir / "raw.jsonl").read_bytes()).hexdigest(),
        "repair_raw_sha256": hashlib.sha256((new_dir / "raw.jsonl").read_bytes()).hexdigest(),
        "note": "Costs remain in source runs; merged output did not incur inference costs",
    }, indent=2))
    grade_run(out_id)
    print(out_id)
    return out_id


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", required=True)
    ap.add_argument("--repair", required=True)
    args = ap.parse_args()
    merge(args.original, args.repair)

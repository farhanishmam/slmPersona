"""Create an isolated, validated input snapshot for the 30-question repair."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import pandas as pd

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT))
from src import data, prompts, reflect, run

TASKS = {"conjunction problem (Linda)", "non-separability of risks and benefits",
         "prob matching vs. max"}


def main():
    items = data.build_items()
    affected = items[items.task.isin(TASKS)]
    assert len(items) == 122 and len(affected) == 30
    for r in items.itertuples():
        prompts.question_payload(r)
    pids = sorted(pd.read_parquet(data.PROCESSED / "personas.parquet").pid.tolist())
    reflect.REFLECTIONS = ROOT / "repair/reflections"
    for size in ("0.6b", "1.7b", "4b"):
        missing = [p for p in pids if reflect.load(f"qwen3-{size}", "persona_summary", p) is None]
        assert not missing, (size, "missing original reflections", len(missing))
    target = ROOT / "data/matrix_repair_20260908"
    target.mkdir(parents=True, exist_ok=True)
    for p in data.PROCESSED.iterdir():
        if p.is_file():
            shutil.copy2(p, target / p.name)
    items.to_parquet(target / "items.parquet", index=False)
    selected = affected.item_id.tolist()
    out = ROOT / "repair"
    (out / "item_ids.json").write_text(json.dumps(selected, indent=2) + "\n")
    n = len(run.build_worklist(pids, None, set(selected)))
    assert n == 39114
    manifest = {
        "reason": "Restore 30 matrix row statements omitted in original prompts",
        "item_ids": selected, "tasks": sorted(TASKS), "personas": len(pids),
        "expected_predictions_per_run": n,
        "models": ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B"],
        "conditions": ["persona_summary_zero_shot", "rich_self_report_grounding_summary"],
        "reflections": "Exact original full-run caches recovered from AWS artifacts",
        "routing": "Regenerated from corrected questions in each run's own cache",
        "data_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in target.iterdir() if p.is_file()},
        "user_budget_remaining_usd": 41,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "data_sha256"}, indent=2))


if __name__ == "__main__":
    main()

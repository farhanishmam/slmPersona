"""Audit the processed tables. Prints counts and distributions; flags anything
off the expectations from the dataset docs and paper.

Usage: python scripts/data/audit_data.py
"""

import json
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())))

PROCESSED = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file()) / "data" / "processed"


def main() -> None:
    personas = pd.read_parquet(PROCESSED / "personas.parquet")
    items = pd.read_parquet(PROCESSED / "items.parquet")
    truth = pd.read_parquet(PROCESSED / "truth.parquet")
    pilot = json.loads((PROCESSED / "pilot_pids.json").read_text())

    print("== personas ==")
    print(f"count: {len(personas)} (expect 2058)")
    for col in ("tok_text", "tok_summary"):
        q = personas[col].quantile([0, 0.25, 0.5, 0.75, 1.0]).astype(int)
        print(f"{col}: min {q[0]}  q25 {q[0.25]}  median {q[0.5]}  q75 {q[0.75]}  max {q[1.0]}")

    print("\n== items ==")
    print(f"scored items: {len(items)} (authors score 122 of the 126 formatted cols)")
    print(f"tasks: {items['task'].nunique()} (expect 17)")
    print(items.groupby("task").size().to_string())
    print("\nby kind:", dict(items.groupby("kind").size()))
    print("by class:", dict(items.groupby("item_class").size()))
    print("anchoring items with context:", int(items["anchoring_decile"].sum()), "(expect 4)")

    print("\n== truth ==")
    n_items = truth["item_id"].nunique()
    per_pid = truth.dropna(subset=["wave1_3"]).groupby("pid").size()
    print(f"pids: {truth['pid'].nunique()}  items: {n_items}")
    print(f"answered (wave1_3 non-null) per pid: median {per_pid.median():.0f}, min {per_pid.min()}, max {per_pid.max()}")
    print(f"wave1_3 missing rate: {truth['wave1_3'].isna().mean():.3f}")
    print(f"wave4  missing rate: {truth['wave4'].isna().mean():.3f}")
    print("(missing is expected: between-subject conditions mean each pid answered ~88 of 122)")

    print("\n== pilot ==")
    print(f"n={pilot['n']} seed={pilot['seed']} first5={pilot['pids'][:5]}")

    ok = len(personas) == 2058 and items["task"].nunique() == 17 and len(items) == 122
    print("\nAUDIT " + ("OK" if ok else "MISMATCH — investigate before proceeding"))


if __name__ == "__main__":
    main()

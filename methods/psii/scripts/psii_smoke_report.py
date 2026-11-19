"""One table for the PSII smoke test: speed, cost, reply format and injection size.

For each smoke run (a few dev-cohort people, all their v6 questions) it reads
runs/<run_id>/{run_config.json,cost.json,raw.jsonl} and the run's v6 scoring
(results/<run_id>/scoring_v6/), and reports:

- seconds per call, and the projected hours and Colab units of a full run
  (129,654 calls for N = 2,058);
- Jay's format gate: v6 invalid questions and zero-credit fields (he rejects any
  setting with even one), plus MC/Matrix answers the parser could not match
  (position 0, zero credit);
- reply problems seen in earlier PSII runs: cut off at the token limit, empty,
  ranges ("10 or 11"), comma numbers ("1,200"), markdown, the model describing
  itself instead of answering, repeated lines until the token limit (a loop),
  "!!!!" (float16 overflow), and
  <think> text;
- v6 accuracy (only a few people, so it is noisy);
- the injection-size check of methods/psii/scripts/psii_injection_ratio.py, when its JSON is
  in --injection-dir.

    python methods/psii/scripts/psii_smoke_report.py --runs-dir runs --results-dir results \\
        --run RUN_A --run RUN_B --injection-dir results/psii_smoke --out results/psii_smoke
"""

from __future__ import annotations

import argparse
import collections
import gzip
import csv
import json
import pathlib
import re

FULL_CALLS = 129_654  # Jay's v6 requests for all 2,058 participants
CHOICE_TYPES = ("MC", "Matrix")
NUMBER_TYPES = ("TE", "Slider")

LIST_MARKER = re.compile(r"^\s*\d+\s*[.):-]\s+")
RANGE = re.compile(r"\d[\d,.]*\s*(?:or|to|[-–])\s*\d", re.I)
COMMA_NUMBER = re.compile(r"\d,\d{3}")
MARKDOWN = re.compile(r"\*\*|^\s*#", re.M)
SELF_DESCRIPTION = re.compile(r"^\s*(?:I am|I'm|As an?\b|My (?:name|age|household))", re.I)

FLAGS = ("cut_off", "empty", "range", "comma_number", "markdown", "describes_self",
         "repeated_lines", "overflow_bangs", "think_text")


def reply_flags(row: dict) -> dict[str, bool]:
    """Problems of one raw.jsonl row. Range and comma checks apply to numeric questions only."""
    text = row.get("raw_output") or ""
    qtype = row.get("question_type")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    numeric = qtype in NUMBER_TYPES
    body = [LIST_MARKER.sub("", ln) for ln in lines]
    max_tokens = row.get("max_tokens")
    cut_off = bool(max_tokens) and int(row.get("completion_tokens") or 0) >= int(max_tokens)
    return {
        "cut_off": cut_off,
        "empty": not text.strip(),
        "range": numeric and any(RANGE.search(b) for b in body),
        "comma_number": numeric and bool(COMMA_NUMBER.search(text)),
        "markdown": bool(MARKDOWN.search(text)),
        "describes_self": bool(SELF_DESCRIPTION.search(text)),
        # a loop runs to the token limit; "50" on all 10 lines of a multi-slider is a real answer
        "repeated_lines": cut_off and bool(lines) and max(collections.Counter(lines).values()) >= 5,
        "overflow_bangs": "!!!!" in text,
        "think_text": "<think>" in text,
    }


def unmatched_choices(field_rows: list[dict], qtypes: dict[tuple[int, str], str]) -> int:
    """MC/Matrix fields whose prediction is position 0: Jay's parser found no option (zero credit)."""
    n = 0
    for f in field_rows:
        if qtypes.get((int(f["pid"]), f["qid"])) not in CHOICE_TYPES:
            continue
        try:
            if float(f["model_prediction"]) == 0:
                n += 1
        except (TypeError, ValueError):
            pass
    return n


def summarize_run(cfg: dict, cost: dict, rows: list[dict], meta: dict | None, field_rows: list[dict],
                  units_per_hour: float) -> dict:
    predict = cost.get("by_stage", {}).get("predict", {})
    calls = int(predict.get("calls") or len(rows))
    s_per_call = predict.get("seconds", 0) / calls if calls else None
    hours = s_per_call * FULL_CALLS / 3600 if s_per_call is not None else None
    flags = collections.Counter()
    for r in rows:
        flags.update(k for k, v in reply_flags(r).items() if v)
    qtypes = {(int(r["pid"]), r["qid"]): r.get("question_type") for r in rows if r.get("qid")}
    coverage = (meta or {}).get("coverage", {})
    invalid = coverage.get("invalid_question_objects")
    zero_credit = coverage.get("zero_credit_unconvertible_fields")
    gate = None
    if meta is not None:
        gate = "passed" if (invalid or 0) == 0 and (zero_credit or 0) == 0 else "failed"
    out = {
        "run_id": cfg.get("run_id"), "model": cfg.get("model"), "condition": cfg.get("condition"),
        "backend": cfg.get("backend"), "people": len({r["pid"] for r in rows}), "replies": len(rows),
        "seconds_per_call": round(s_per_call, 4) if s_per_call is not None else None,
        "full_run_hours": round(hours, 1) if hours is not None else None,
        "full_run_units": round(hours * units_per_hour) if hours is not None else None,
        "format_gate": gate, "invalid_questions": invalid, "zero_credit_fields": zero_credit,
        "unmatched_choice_fields": unmatched_choices(field_rows, qtypes) if field_rows else None,
        "accuracy_pct": round(100 * meta["mean_model_accuracy"], 2) if meta else None,
    }
    out.update({f: flags.get(f, 0) for f in FLAGS})
    return out


def read_jsonl(path: pathlib.Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def injection_rows(injection_dir: pathlib.Path) -> list[dict]:
    out = []
    for p in sorted(injection_dir.glob("*_injection.json")):
        d = json.loads(p.read_text())
        for layer, s in d["layers"].items():
            out.append({"model": d["model"], "layer": int(layer), "hidden_norm": round(s["hidden_norm_median"], 1),
                        "injection_norm": round(s["injection_norm_median"], 1), "noise_norm": round(s["noise_norm"], 1),
                        "ratio_median": round(s["injection_ratio_median"], 3),
                        "ratio_max": round(s["injection_ratio_max"], 3),
                        "with_noise_median": round(s["injection_plus_noise_ratio_median"], 3),
                        "nonfinite_prompts": d["nonfinite_prompts"],
                        "next_token_changed_rate": round(d["next_token_changed_rate"], 3)})
    return out


def markdown_table(rows: list[dict], cols: list[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--run", action="append", default=[], metavar="RUN_ID")
    ap.add_argument("--injection-dir", default=None)
    ap.add_argument("--units-per-hour", type=float, default=6.73, help="Colab A100 (40 GB) rate")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    runs = []
    for rid in args.run:
        run = pathlib.Path(args.runs_dir) / rid
        cfg = json.loads((run / "run_config.json").read_text())
        cost = json.loads((run / "cost.json").read_text()) if (run / "cost.json").exists() else {}
        scoring = pathlib.Path(args.results_dir) / rid / "scoring_v6"
        meta = json.loads((scoring / "experiment_metadata.json").read_text()) \
            if (scoring / "experiment_metadata.json").exists() else None
        fields = []
        if (scoring / "all_field_scores.csv.gz").exists():
            with gzip.open(scoring / "all_field_scores.csv.gz", "rt") as f:
                fields = list(csv.DictReader(f))
        runs.append(summarize_run(cfg, cost, read_jsonl(run / "raw.jsonl"), meta, fields, args.units_per_hour))

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run_cols = ["model", "condition", "people", "replies", "seconds_per_call", "full_run_hours", "full_run_units",
                "format_gate", "invalid_questions", "zero_credit_fields", "unmatched_choice_fields", *FLAGS,
                "accuracy_pct"]
    parts = ["# PSII smoke test", "", "## Runs", "", markdown_table(runs, run_cols), ""]
    per_model = collections.defaultdict(float)
    for r in runs:
        per_model[r["model"]] += r["full_run_units"] or 0
    parts += ["## Projected full runs (N = 2,058, all conditions above)", "",
              markdown_table([{"model": m, "units": round(u)} for m, u in per_model.items()]
                             + [{"model": "total", "units": round(sum(per_model.values()))}], ["model", "units"]), ""]
    inj = injection_rows(pathlib.Path(args.injection_dir)) if args.injection_dir else []
    if inj:
        parts += ["## Injection size (median hidden-state norm at each injection layer)", "",
                  markdown_table(inj, list(inj[0].keys())), "",
                  "Jay (Qwen3-8B, block 17): ratio 0.116 (alpha 4) passed his format gate; "
                  "0.232 (alpha 8) failed it.", ""]
    parts += ["Accuracy covers only the smoke-test people, so it is noisy. "
              "Projected hours assume the smoke test's seconds per call.", ""]
    text = "\n".join(parts)
    (out / "smoke_report.md").write_text(text)
    with open(out / "smoke_report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0].keys()) if runs else run_cols)
        w.writeheader()
        w.writerows(runs)
    print(text)


if __name__ == "__main__":
    main()

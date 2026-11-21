"""Identity sensitivity (iota) and attribution ratio (rho) under the frozen V6 scorer.

    iota(Y) = A_R(Y) - E_sigma[A_R(Y_sigma)]
    rho     = iota(twin) / iota(human retest)

A is the V6 cohort accuracy: each field scored as `v6_core.score_field` scores it,
each participant the mean of 17 task means, the cohort the mean over participants.
Y_sigma scores each person's truth against a stranger's prediction.

Twin-2K-500 shows different people different versions of a question (between-
subject designs: framing, anchors, conjunction and probability-matching variants,
person-specific Pricing prices). A stranger who saw another version is not a
valid identity control: even a twin with no persona answers the versions
differently, so a plain shuffle loses accuracy without any person in the twin.
Here a field's strangers are only the other people who saw the identical question
(same context and question object, the person's own answer excluded), and
E_sigma is the exact expectation over them (no seed). R keeps the fields with at
least one such stranger and is used for both terms. Accuracy is linear in field
scores with fixed weights, so this equals the expectation of a whole-person
shuffle restricted to matching designs. A donor's unconvertible reply keeps zero
credit. The human retest gets the same treatment (Wave 4 answers vs Waves 1-3).

Checks: vectorized field scores equal saved field scores on every own pair and
`v6_core.score_field` on sampled stranger pairs; A on all fields equals the
run's participant summary; human accuracy equals the frozen benchmark.

    python evaluation/identity_sensitivity/scripts/identity_sensitivity_v6.py \
        --run label=path/to/scoring_v6_folder [--run ...] --out evaluation/identity_sensitivity/results/v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT))
from evaluation.scoring import score_v6  # noqa: E402

core = score_v6.core
EXPECTED_HUMAN = score_v6.EXPECTED_HUMAN_ACCURACY
CHECK_PAIRS, CHECK_SEED = 20_000, 0


def question_keys(cohort) -> tuple[pd.DataFrame, dict, dict]:
    """(pid, column) -> key of the exact question shown; column -> spec; anchor cuts."""
    rows, specs = [], {}
    for pid, person in cohort.people.items():
        key_of = {}
        for it in person.items:
            q = {k: v for k, v in it["question"].items() if k != "Answers"}
            key_of[q["QuestionID"]] = hashlib.sha1(
                json.dumps([it["context_text"], q], sort_keys=True, default=str).encode()).hexdigest()
        for spec in person.specs:
            specs.setdefault(spec["column"], {k: spec[k] for k in ("column", "score_type", "minimum", "maximum")})
            rows.append((pid, spec["column"], key_of[spec["qid"]]))
    return pd.DataFrame(rows, columns=["pid", "column", "qkey"]), specs, cohort.anchor_cuts


def scores(pred: np.ndarray, truth: np.ndarray, spec: dict, cuts) -> np.ndarray:
    """score_field broadcast over pred (donors) x truth (recipients); NaN pred -> NaN."""
    st = spec["score_type"]
    p, t = pred[None, :], truth[:, None]
    if st == "binary":
        out = (p == t).astype(float)
    elif st in ("ordinal", "numeric"):
        lo, hi = float(spec["minimum"]), float(spec["maximum"])
        out = np.clip(1.0 - np.abs(p - t) / (hi - lo), 0.0, 1.0)
        out = np.where((p < lo) | (p > hi), 0.0, out)
    elif st == "anchor_decile":
        c = cuts[spec["column"]]
        dec = np.vectorize(lambda v: np.nan if np.isnan(v) else core.to_decile(v, c), otypes=[float])
        out = 1.0 - np.abs(dec(pred)[None, :] - dec(truth)[:, None]) / 9.0
    else:
        raise ValueError(st)
    return np.where(np.isnan(p) | np.isnan(t), np.nan, out)


def expected_fields(f: pd.DataFrame, pred_col: str, specs, cuts) -> pd.DataFrame:
    """Own score and exact mean stranger score per (pid, column), within same-question groups."""
    own = np.full(len(f), np.nan)
    stranger = np.full(len(f), np.nan)
    for (col, _), g in f.groupby(["column", "qkey"], sort=False):
        idx = g.index.to_numpy()
        pred = g[pred_col].to_numpy(float)
        if pred_col == "model_prediction":
            pred = np.where(g["invalid"].to_numpy(bool), -np.inf, pred)  # never matches, never in range
        truth = g["wave13_truth"].to_numpy(float)
        s = scores(np.where(np.isneginf(pred), np.nan, pred), truth, specs[col], cuts)
        if pred_col == "model_prediction":
            inv = g["invalid"].to_numpy(bool)
            s[:, inv] = np.where(np.isnan(truth)[:, None], np.nan, 0.0)
        own[idx] = np.diag(s)
        if len(idx) > 1:
            np.fill_diagonal(s, np.nan)
            with np.errstate(invalid="ignore"):
                stranger[idx] = np.nanmean(s, axis=1)
    return pd.DataFrame({"own": own, "stranger": stranger}, index=f.index)


def accuracy(f: pd.DataFrame, col: str) -> float:
    return float(f.groupby(["pid", "task"])[col].mean().groupby("pid").mean().mean())


def one_file(folder: pathlib.Path, suffix: str) -> pathlib.Path:
    """The single file in `folder` named *<suffix> (pipeline and team notebooks prefix names differently)."""
    hits = sorted(folder.glob(f"*{suffix}"))
    if len(hits) != 1:
        raise RuntimeError(f"expected one *{suffix} in {folder}; found {[h.name for h in hits]}")
    return hits[0]


def check_strangers(f, pred_col, specs, cuts, rng):
    """Sampled stranger pairs: vectorized score equals v6_core.score_field."""
    members = f.groupby(["column", "qkey"], sort=False).indices
    groups = [ix for ix in members.values() if len(ix) > 1]
    for _ in range(CHECK_PAIRS):
        ix = groups[rng.integers(len(groups))]
        i, j = rng.choice(ix, size=2, replace=False)
        col = f.at[i, "column"]
        spec = specs[col]
        if pred_col == "model_prediction" and f.at[j, "invalid"]:
            continue
        p, t = f.at[j, pred_col], f.at[i, "wave13_truth"]
        ref = core.score_field(None if pd.isna(p) else p, None if pd.isna(t) else t, spec, cuts)
        got = scores(np.array([p], float), np.array([t], float), spec, cuts)[0, 0]
        if not (np.isnan(ref) and np.isnan(got)) and abs(ref - got) > 1e-12:
            raise RuntimeError(f"stranger score mismatch on {col}: {got} vs {ref}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", action="append", required=True, help="label=path to a run's scoring folder")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    keys, specs, cuts = question_keys(score_v6.load_cohort())
    rng = np.random.default_rng(CHECK_SEED)
    rows, human = [], None
    for item in args.run:
        label, path = item.split("=", 1)
        path = pathlib.Path(path)
        f = pd.read_csv(one_file(path, "all_field_scores.csv.gz"), dtype={"pid": str})
        f = f.merge(keys, on=["pid", "column"], how="left", validate="one_to_one")
        if f["qkey"].isna().any():
            raise RuntimeError(f"{label}: fields without a question key")
        f["invalid"] = f["model_prediction"].isna() & (f["model_accuracy"] == 0)
        e = expected_fields(f, "model_prediction", specs, cuts)
        saved = f["model_accuracy"].to_numpy(float)
        if not np.allclose(np.nan_to_num(e.own.to_numpy(), nan=-1), np.nan_to_num(saved, nan=-1), atol=1e-12):
            raise RuntimeError(f"{label}: own scores do not reproduce saved field scores")
        check_strangers(f, "model_prediction", specs, cuts, rng)
        a_all = accuracy(f.assign(own=e.own), "own")
        a_saved = float(pd.read_csv(one_file(path, "participant_summary.csv"))["model_accuracy"].mean())
        if abs(a_all - a_saved) > 1e-9:
            raise RuntimeError(f"{label}: accuracy {a_all} differs from participant summary {a_saved}")
        r = f.assign(own=e.own, stranger=e.stranger)[e.stranger.notna()]
        a_r, s_r = accuracy(r, "own"), accuracy(r, "stranger")
        if human is None:
            h = expected_fields(f, "wave4_response", specs, cuts)
            if abs(accuracy(f.assign(own=h.own), "own") - EXPECTED_HUMAN) > 1e-9:
                raise RuntimeError("human accuracy differs from the frozen benchmark")
            check_strangers(f, "wave4_response", specs, cuts, rng)
            hr = f.assign(own=h.own, stranger=h.stranger)[h.stranger.notna()]
            human = {"accuracy_pct": 100 * EXPECTED_HUMAN, "accuracy_R_pct": 100 * accuracy(hr, "own"),
                     "stranger_R_pct": 100 * accuracy(hr, "stranger"), "fields_R": int(len(hr))}
            human["iota_pp"] = human["accuracy_R_pct"] - human["stranger_R_pct"]
        rows.append({"label": label, "source": str(path), "participants": f.pid.nunique(), "fields": len(f),
                     "fields_R": int(len(r)), "invalid_fields": int(f.invalid.sum()),
                     "accuracy_pct": 100 * a_all, "accuracy_R_pct": 100 * a_r, "stranger_R_pct": 100 * s_r,
                     "iota_pp": 100 * (a_r - s_r), "rho": 100 * (a_r - s_r) / human["iota_pp"]})
        print(f"{label}: A={100 * a_all:.2f}  iota={100 * (a_r - s_r):.3f} pp  rho={rows[-1]['rho']:.4f}")
    pd.DataFrame(rows).to_csv(out / "identity_sensitivity.csv", index=False)
    meta = {"protocol": "same-question stranger expectation, V6 scorer", "human_retest": human,
            "dataset_revision": score_v6.DATASET_REVISION, "stranger_score_check_pairs_per_run": CHECK_PAIRS}
    (out / "identity_sensitivity_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"human retest: iota={human['iota_pp']:.3f} pp on {human['fields_R']} fields")


if __name__ == "__main__":
    main()

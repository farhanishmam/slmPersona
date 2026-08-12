"""Toubia et al. accuracy metric — faithful port of the authors' evaluation code.

Source: data/raw/authors_repo/evaluation/mad_accuracy_evaluation.py
(github.com/tianyipeng-lab/Digital-Twin-Simulation).

The headline number (paper Table 2: test-retest 81.72%, GPT-4.1-mini text
persona 71.72%, random 59.17%) is computed as:

    per respondent: for each of 17 tasks, mean over that task's valid columns
    of |pred - truth| / range  ->  mean over tasks  ->  1 - mean over respondents

where "valid" requires non-NaN in every compared frame (so unparseable LLM
answers are DROPPED under the authors' protocol, not scored 0), and the four
anchoring columns (Q164/Q166, Q168/Q170) are decile-transformed using
thresholds from the pooled wave1-3 answer distribution before differencing.

Note: paper footnote 5 says deciles come from wave-2 answers, but the authors'
code derives them from the wave1-3 ground-truth CSV. We mirror the code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Column ranges and task mapping — ported verbatim (keys uppercased, including
# the trailing/odd spaces present in the formatted CSV headers).
# ---------------------------------------------------------------------------


def _column_minmax() -> dict[str, tuple[float, float]]:
    mm: dict[str, tuple[float, float]] = {}
    mm.update({f"FALSE CONS. SELF _{i}": (1, 5) for i in range(1, 11)})
    mm.update({f"FALSE CONS. OTHERS _{i}": (0, 100) for i in [1, 2, 3, 4, 5, 6, 7, 10, 11, 12]})
    mm["Q156_1"] = (0, 100)
    mm["FORM A _1"] = (0, 100)
    for c in ["157", "158"] + [f"160_{i}" for i in (1, 2, 3)] + [f"159_{i}" for i in (1, 2, 3)]:
        mm[f"Q{c}"] = (1, 6)
    for c in ("161", "162"):
        mm[f"Q{c}"] = (1, 7)
    for c in ("164", "166", "168", "170"):
        mm[f"Q{c}"] = (1, 10)  # after decile transform
    for c in ("171", "172", "173", "174", "175", "176"):
        mm[f"Q{c}"] = (1, 5)
    for c in ("177", "178", "179"):
        mm[f"Q{c}"] = (1, 6)
    mm["Q181"] = (0, 20)
    mm["Q182"] = (0, 20)
    for c in ("183", "184"):
        mm[f"Q{c}"] = (1, 2)
    for c in ("189", "190", "191"):
        mm[f"Q{c}"] = (1, 10)
    for c in ("192", "193"):
        mm[f"Q{c}"] = (1, 2)
    for c in ("194", "195"):
        mm[f"Q{c}"] = (1, 6)
    mm.update({f"Q198_{i}": (1, 2) for i in range(1, 11)})
    mm.update({f"Q203_{i}": (1, 2) for i in range(1, 7)})
    mm.update({f"NONSEPARABILTY BENE _{i}": (1, 7) for i in range(1, 5)})
    mm.update({f"NONSEPARABILITY RIS _{i}": (1, 7) for i in range(1, 5)})
    mm["OMISSION BIAS "] = (1, 4)
    mm["DENOMINATOR NEGLECT "] = (1, 2)
    mm.update({f"{i}_Q295": (1, 2) for i in range(1, 41)})
    return mm


def _col_to_task() -> dict[str, str]:
    raw = {
        **{f"False Cons. self _{i}": "false consensus" for i in range(1, 11)},
        **{f"False cons. others _{i}": "false consensus" for i in [1, 2, 3, 4, 5, 6, 7, 10, 11, 12]},
        "Q156_1": "base rate",
        "Form A _1": "base rate",
        "Q157": "framing problem",
        "Q158": "framing problem",
        **{f"Q160_{i}": "conjunction problem (Linda)" for i in [1, 2, 3]},
        **{f"Q159_{i}": "conjunction problem (Linda)" for i in [1, 2, 3]},
        "Q161": "outcome bias",
        "Q162": "outcome bias",
        "Q164": "anchoring and adjustment",
        "Q166": "anchoring and adjustment",
        "Q168": "anchoring and adjustment",
        "Q170": "anchoring and adjustment",
        **{f"Q17{i}": "less is more" for i in range(1, 10)},
        "Q181": "sunk cost fallacy",
        "Q182": "sunk cost fallacy",
        "Q183": "absolute vs. relative savings",
        "Q184": "absolute vs. relative savings",
        "Q189": "WTA/WTP-Thaler",
        "Q190": "WTA/WTP-Thaler",
        "Q191": "WTA/WTP-Thaler",
        "Q192": "Allais",
        "Q193": "Allais",
        "Q194": "myside",
        "Q195": "myside",
        **{f"Q198_{i}": "prob matching vs. max" for i in range(1, 11)},
        **{f"Q203_{i}": "prob matching vs. max" for i in range(1, 7)},
        **{f"nonseparabilty bene _{i}": "non-separability of risks and benefits" for i in range(1, 5)},
        **{f"nonseparability ris _{i}": "non-separability of risks and benefits" for i in range(1, 5)},
        "Omission bias ": "omission",
        "Denominator neglect ": "denominator neglect",
        **{f"{i}_Q295": "pricing" for i in range(1, 41)},
    }
    return {k.upper(): v for k, v in raw.items()}


COLUMN_MINMAX = _column_minmax()
COL_TO_TASK = _col_to_task()
DECILE_GROUPS = [("Q164", "Q166"), ("Q168", "Q170")]

# ---------------------------------------------------------------------------
# Loading / cleaning
# ---------------------------------------------------------------------------


def load_formatted_csv(path) -> pd.DataFrame:
    """Read a responses_*_formatted.csv the way the authors do."""
    df = pd.read_csv(path, skiprows=[1])
    df.columns = df.columns.str.upper()
    df = df.drop(columns=[c for c in df.columns if c == "WAVE"], errors="ignore")
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.set_index("TWIN_ID")


def decile_thresholds(reference: pd.DataFrame) -> dict[tuple[str, str], np.ndarray]:
    """Thresholds (10th..90th percentile) from the pooled reference answers."""
    out = {}
    for group in DECILE_GROUPS:
        cols = [c for c in group if c in reference.columns]
        if not cols:
            continue
        pooled = pd.concat([reference[c] for c in cols]).dropna()
        if len(pooled):
            out[group] = np.percentile(pooled, np.arange(10, 100, 10))
    return out


def _assign_decile(value, thresholds) -> float:
    if pd.isna(value):
        return np.nan
    for i, t in enumerate(thresholds):
        if value <= t:
            return i + 1
    return 10


def apply_decile_transform(df: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    df = df.copy()
    for group, th in thresholds.items():
        for col in group:
            if col in df.columns:
                df[col] = df[col].apply(lambda x: _assign_decile(x, th))
    return df


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def per_item_deviation(pred: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Normalized |pred - truth| / range for every scored column (NaN where
    either side is missing). Inputs must already be decile-transformed."""
    cols = [c for c in truth.columns if c in pred.columns and c in COLUMN_MINMAX]
    idx = pred.index.intersection(truth.index)
    out = {}
    for col in cols:
        mn, mx = COLUMN_MINMAX[col]
        out[col] = (pred.loc[idx, col] - truth.loc[idx, col]).abs() / (mx - mn)
    return pd.DataFrame(out, index=idx)


def respondent_task_accuracy(deviations: pd.DataFrame) -> pd.DataFrame:
    """pid × task accuracy: 1 - mean deviation over the task's valid columns."""
    task_of = {c: COL_TO_TASK[c] for c in deviations.columns if c in COL_TO_TASK}
    grouped = deviations[list(task_of)].T.groupby(pd.Series(task_of))
    return (1 - grouped.mean()).T  # mean skips NaN; all-NaN task -> NaN


def per_person_accuracy(deviations: pd.DataFrame) -> pd.Series:
    """1 - mean over tasks of mean task deviation, per respondent."""
    return respondent_task_accuracy(deviations).mean(axis=1)


def headline_accuracy(pred: pd.DataFrame, truth: pd.DataFrame) -> float:
    """The paper's Table 2 number: mean over respondents of per-person accuracy."""
    return float(per_person_accuracy(per_item_deviation(pred, truth)).mean())


def random_baseline(like: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Uniform integer draw per column over its [min, max] (post-decile scale)."""
    rng = np.random.default_rng(seed)
    cols = [c for c in like.columns if c in COLUMN_MINMAX]
    return pd.DataFrame(
        {
            c: rng.integers(int(COLUMN_MINMAX[c][0]), int(COLUMN_MINMAX[c][1]) + 1, size=len(like))
            for c in cols
        },
        index=like.index,
    )


def mask_to_common(*frames: pd.DataFrame) -> list[pd.DataFrame]:
    """Authors' validity protocol: keep a cell only if it is non-NaN in EVERY
    frame (they require wave1_3, wave4 and llm all present). Returns masked
    copies restricted to shared respondents and scored columns."""
    ids = frames[0].index
    for f in frames[1:]:
        ids = ids.intersection(f.index)
    cols = set(COLUMN_MINMAX)
    for f in frames:
        cols &= set(f.columns)
    cols = sorted(cols)
    valid = np.logical_and.reduce([f.loc[ids, cols].notna().to_numpy() for f in frames])
    out = []
    for f in frames:
        m = f.loc[ids, cols].copy()
        m[~valid] = np.nan
        out.append(m)
    return out

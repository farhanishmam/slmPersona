"""Parametric Social Identity Injection (PSII) — Wang et al., KDD'26
(arXiv:2603.16142), adapted from their released code (github.com/halsayxi/PSII,
mirrored logic from activation_steer.py / vectors.py / run.sh).

PSII is a REPRESENTATION-level method: per-attribute "demographic vectors"
(mean hidden-state difference between a value and its attribute marginal) are
added to hidden states at hierarchically chosen layers during generation, with
calibrated Gaussian noise for intra-group heterogeneity, alongside a short
demographic profile in the prompt.

Adaptations for Twin-2K-500, each logged in every report:
  - Attributes are Twin-2K's 14 wave-1 demographics (QID11..QID24); WVS had no
    age/race steering — we include them in the upper tier.
  - The multilingual "value vector" branch is dropped (monolingual US sample);
    this equals the authors' own `demographic_vectors,prompt_engineering`
    ablation, which they report.
  - Noise is SEEDED per persona for reproducibility (theirs is not): the seed
    is psii.seed + pid, and run.py arms a fresh Steerer for every call, so
    each question of one persona replays the same noise sequence. Correct and
    Shuffled use the recipient's seed, so their noise is paired.
  - Tier layers are depth fractions (50%/64%/79%) matching their per-model
    `vector_q_codes` (e.g. qwen2.5-7b: 14/18/22 of 28 layers).

Hyperparameters (their run.sh): coef=2.0, positions="all" (whole prompt once,
then each newly generated token), per-model noise_std. config.yaml uses their
qwen2.5-7b value (0.3) for every model until the noise is calibrated.
"""

from __future__ import annotations

import pathlib
import re

import pandas as pd

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
RAW = ROOT / "data" / "raw"
VECTORS = ROOT / "psii_vectors"

# ---------------------------------------------------------------------------
# Attribute registry
#
# tier: which depth fraction of the network receives this attribute's vector,
# mirroring the paper's hierarchy — lower = life structure / feasibility,
# mid = background & perspective, upper = status, ideology, structured identity.
# ---------------------------------------------------------------------------

TIER_FRACS = {"lower": 0.50, "mid": 0.64, "upper": 0.79}

# attr -> (QID, tier, profile template, probe-role template)
# {v} is the cleaned option label.
ATTRIBUTES: dict[str, dict] = {
    "household_size": dict(qid="QID23", tier="lower",
        profile="Including yourself, {v} people live in your household.",
        role="Including yourself, {v} people live in your household."),
    "region": dict(qid="QID11", tier="mid",
        profile="You live in the {v} region of the United States.",
        role="You live in the {v} region of the United States."),
    "citizenship": dict(qid="QID16", tier="mid",
        profile="You {v} a citizen of the United States.",
        role="You {v} a citizen of the United States."),
    "religion": dict(qid="QID18", tier="mid",
        profile="Your religion is: {v}.",
        role="Your religion is: {v}."),
    "attendance": dict(qid="QID19", tier="mid",
        profile="Aside from weddings and funerals, you attend religious services {v}.",
        role="Aside from weddings and funerals, you attend religious services {v}."),
    "gender": dict(qid="QID12", tier="upper",
        profile="Your sex assigned at birth is {v}.",
        role="Your sex assigned at birth is {v}."),
    "age": dict(qid="QID13", tier="upper",
        profile="You are {v} years old.",
        role="You are {v} years old."),
    "education": dict(qid="QID14", tier="upper",
        profile="Your highest level of schooling is: {v}.",
        role="Your highest level of schooling is: {v}."),
    "race": dict(qid="QID15", tier="upper",
        profile="Your race or origin is {v}.",
        role="Your race or origin is {v}."),
    "marital": dict(qid="QID17", tier="upper",
        profile="Your marital status: {v}.",
        role="Your marital status: {v}."),
    "party": dict(qid="QID20", tier="upper",
        profile="In politics today, you consider yourself: {v}.",
        role="In politics today, you consider yourself: {v}."),
    "income": dict(qid="QID21", tier="upper",
        profile="Last year, your total family income before taxes was {v}.",
        role="Last year, your total family income before taxes was {v}."),
    "ideology": dict(qid="QID22", tier="upper",
        profile="You would describe your political views as {v}.",
        role="You would describe your political views as {v}."),
    "employment": dict(qid="QID24", tier="upper",
        profile="Your current employment status is: {v}.",
        role="Your current employment status is: {v}."),
}

# Generic opinion probes paired with each value's role sentence when building
# demographic vectors ("role instructions that probe the semantic implications
# of this attribute" — paper Sec 3.1.2). 8 probes per value.
PROBES = [
    "Describe how you typically spend a weekend.",
    "What matters most to you when making a major purchase?",
    "How do you feel about the direction the country is heading?",
    "Describe your ideal job or daily occupation.",
    "What do you value most in life, and why?",
    "How do you usually make important decisions?",
    "What worries you most about the future?",
    "Describe your relationship with your local community.",
]

PROBE_SYSTEM = "You are a survey respondent answering questions about yourself honestly and in character."


def _clean_label(label: str) -> str:
    """Option label -> natural-language fragment: drop state lists etc."""
    label = re.sub(r"\s*\([^)]*\)", "", label).strip()
    return label


def _special_value(attr: str, label: str) -> str:
    if attr == "citizenship":
        return "are" if label.lower().startswith("yes") else "are not"
    return _clean_label(label)


def load_attribute_options() -> dict[str, list[str]]:
    """attr -> option labels (1-based order) from the question catalog."""
    import json

    cat = json.load(open(RAW / "question_catalog_and_human_response_csv" / "question_catalog.json"))
    by_qid = {}
    for q in cat:
        if q["QuestionID"] not in by_qid:
            by_qid[q["QuestionID"]] = q
    out = {}
    for attr, spec in ATTRIBUTES.items():
        out[attr] = by_qid[spec["qid"]]["Options"]
    return out


def load_demographics() -> pd.DataFrame:
    """pid x attr -> 1-based option index, complete for all 2,058 respondents."""
    w1 = pd.read_csv(
        RAW / "question_catalog_and_human_response_csv" / "wave1_3_response.csv",
        low_memory=False,
        usecols=["pid"] + [s["qid"] for s in ATTRIBUTES.values()],
    )
    df = w1.rename(columns={s["qid"]: a for a, s in ATTRIBUTES.items()}).set_index("pid")
    return df.astype(int)


def render_role(attr: str, label: str, probe: str) -> tuple[str, str]:
    """(system, user) for one vector-construction probe call."""
    v = _special_value(attr, label)
    return PROBE_SYSTEM, ATTRIBUTES[attr]["role"].format(v=v) + " " + probe


def render_profile(demo_row: pd.Series, options: dict[str, list[str]]) -> str:
    """Short second-person demographic profile (the PSII prompt-level half)."""
    lines = []
    for attr in ATTRIBUTES:
        label = options[attr][int(demo_row[attr]) - 1]
        lines.append(ATTRIBUTES[attr]["profile"].format(v=_special_value(attr, label)))
    return " ".join(lines)


def tier_layer(tier: str, n_layers: int) -> int:
    """Depth-fraction layer index (0-based) for a tier, per their run.sh ratios."""
    return max(0, min(n_layers - 1, round(TIER_FRACS[tier] * n_layers) - 1))


def vectors_dir(model_short: str) -> pathlib.Path:
    return VECTORS / model_short


def vector_path(model_short: str, attr: str, value: int) -> pathlib.Path:
    return vectors_dir(model_short) / f"{attr}_{value}.pt"


def bank_digest(model_short: str) -> str:
    """SHA-256 over (file name, file SHA-256) of one model's vector bank, so a
    run records exactly which vectors it injected."""
    import hashlib

    h = hashlib.sha256()
    for p in sorted(vectors_dir(model_short).iterdir()):
        if p.is_file():
            h.update(f"{p.name}\0{hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode())
    return h.hexdigest()


def dev_cohort(pids: list[int], n: int = 200, seed: int = 42) -> list[int]:
    """The development cohort for PSII smoke tests and any tuning, as in Jay's
    N=200 / N=1,858 split: a seeded draw from the sorted pids, in draw order.
    Its complement is the holdout; choose settings on this cohort only. His
    exact cohort lives on his Drive, so the members differ."""
    import numpy as np

    order = sorted(int(p) for p in pids)
    rng = np.random.default_rng(seed)
    return [order[i] for i in rng.choice(len(order), size=n, replace=False)]


def load_persona_steering(model_short: str, demo_row: pd.Series) -> list[tuple[int, "object"]]:
    """-> [(layer_idx, vector_tensor)] for one persona; summed per layer by the
    steerer. Missing vector files raise — a partial vector bank must never
    silently degrade into an unsteered run."""
    import torch

    out = []
    for attr in ATTRIBUTES:
        p = vector_path(model_short, attr, int(demo_row[attr]))
        if not p.exists():
            raise FileNotFoundError(
                f"PSII vector missing: {p} — run scripts/build_psii_vectors.py first")
        data = torch.load(p, weights_only=False)
        for layer_idx, vec in data.items():
            out.append((int(layer_idx), vec))
    return out


class Steerer:
    """Forward-hook injection, mirroring the authors' ActivationSteerer with
    positions='all': the summed per-layer vector (+ per-token seeded noise) is
    added to every prompt token once at prefill, then to the newest token at
    each decode step.
    """

    def __init__(self, model, per_layer: dict[int, "object"], coef: float,
                 noise_std: float, seed: int):
        import torch

        self.torch = torch
        self.model = model
        p = next(model.parameters())
        self.per_layer = {li: v.to(dtype=p.dtype, device=p.device) for li, v in per_layer.items()}
        self.coef = float(coef)
        self.noise_std = float(noise_std)
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self._handles = []
        self._prefilled: set[int] = set()

    def _locate(self, idx: int):
        layers = self.model.model.layers  # llama/qwen layout
        return layers[idx]

    def _make_hook(self, layer_idx: int):
        def hook(_module, _ins, out):
            t = out[0] if isinstance(out, tuple) else out
            steer = self.coef * self.per_layer[layer_idx]
            if self.noise_std > 0:
                noise = self.torch.randn(steer.shape, generator=self.gen, device="cpu")
                steer = steer + self.noise_std * noise.to(steer.device, steer.dtype)
            t2 = t.clone()
            if layer_idx not in self._prefilled:
                t2[:, :, :] += steer  # whole prompt, once
                self._prefilled.add(layer_idx)
            else:
                t2[:, -1, :] += steer  # each newly generated token
            return (t2, *out[1:]) if isinstance(out, tuple) else t2

        return hook

    def __enter__(self):
        for li in self.per_layer:
            self._handles.append(self._locate(li).register_forward_hook(self._make_hook(li)))
        return self

    def __exit__(self, *_exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._prefilled.clear()


def sum_per_layer(vectors: list[tuple[int, "object"]]) -> dict[int, "object"]:
    """Sum same-layer vectors (injection is additive, so one hook per layer)."""
    per: dict[int, "object"] = {}
    for li, v in vectors:
        per[li] = v if li not in per else per[li] + v
    return per


def derangement(pids: list[int], seed: int = 42) -> dict[int, int]:
    """recipient pid -> donor pid for the Shuffled control: a seeded bijection
    with no fixed points (Sattolo's algorithm draws a single random cycle).
    Mirrors Jay's frozen seed-42 derangement; his exact mapping lives on his
    Drive, so the donors themselves differ. The mapping depends only on the
    sorted pid list and the seed, never on outcomes."""
    import numpy as np

    order = sorted(int(p) for p in pids)
    perm = list(range(len(order)))
    rng = np.random.default_rng(seed)
    for i in range(len(perm) - 1, 0, -1):
        j = int(rng.integers(0, i))  # j < i: Sattolo, not Fisher-Yates
        perm[i], perm[j] = perm[j], perm[i]
    return {order[i]: order[perm[i]] for i in range(len(order))}

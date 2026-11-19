"""PSII: demographics, profiles, tier math, and steerer injection semantics."""

import pathlib
import sys

import pandas as pd
import pytest

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT))

from src import conditions, prompts, psii

torch = pytest.importorskip("torch")


# --- registry / demographics ------------------------------------------------

def test_demographics_complete():
    demo = psii.load_demographics()
    assert demo.shape == (2058, 14)
    assert demo.notna().all().all()
    opts = psii.load_attribute_options()
    for attr in psii.ATTRIBUTES:  # every observed value has a catalog label
        assert demo[attr].max() <= len(opts[attr])
        assert demo[attr].min() >= 1


def test_tier_layers_match_authors_run_sh():
    # qwen2.5-7b has 28 layers; their vector_q_codes use 14/18/22 (1-based)
    assert psii.tier_layer("lower", 28) == 13
    assert psii.tier_layer("mid", 28) == 17
    assert psii.tier_layer("upper", 28) == 21


def test_profile_renders_all_attributes():
    demo = psii.load_demographics()
    opts = psii.load_attribute_options()
    profile = psii.render_profile(demo.loc[1], opts)
    assert "Midwest" in profile and "Female" in profile and "30-49" in profile
    assert profile.count(".") >= 14  # one sentence per attribute


def test_profile_prompt_uses_toubia_contract():
    items = pd.read_parquet(ROOT / "data" / "processed" / "items.parquet").set_index(
        "item_id", drop=False)
    cond = conditions.get("psii_demographic")
    system, user = prompts.render_for_condition(cond, None, items.loc["Q161"], profile="[PROFILE]")
    assert "[PROFILE]" in user
    assert "Reply with only the number" in user  # same elicitation as zero-shot
    assert "Persona Profile" not in user  # no persona dump


# --- steerer ---------------------------------------------------------------

class TinyBlock(torch.nn.Module):
    def forward(self, x):
        return x  # identity: outputs equal inputs, so injections are additive


class TinyModel(torch.nn.Module):
    """Minimal model with the llama-style .model.layers list the steerer expects."""

    def __init__(self, hidden=8, n_layers=4):
        super().__init__()
        inner = torch.nn.Module()
        inner.layers = torch.nn.ModuleList([TinyBlock() for _ in range(n_layers)])
        self.model = inner
        self._dummy = torch.nn.Parameter(torch.zeros(1))  # for next(parameters())

    def forward(self, x):
        for layer in self.model.layers:
            x = layer(x)
        return x


def test_steerer_prefill_then_decode_semantics():
    m = TinyModel()
    v = torch.ones(8)
    with psii.Steerer(m, {1: v}, coef=2.0, noise_std=0.0, seed=0):
        prompt = torch.zeros(1, 5, 8)
        out = m(prompt)
        # prefill: every position of layer>1 sees +coef*v exactly once
        assert torch.allclose(out, torch.full((1, 5, 8), 2.0))
        step = m(torch.zeros(1, 6, 8))
        # decode step: only the last position is steered now
        assert torch.allclose(step[0, -1], torch.full((8,), 2.0))
        assert torch.allclose(step[0, :5], torch.zeros(5, 8))
    # hooks removed: no injection after exit
    assert torch.allclose(m(torch.zeros(1, 3, 8)), torch.zeros(1, 3, 8))


def test_steerer_noise_seeded_reproducible():
    m = TinyModel()
    v = torch.zeros(8)
    outs = []
    for _ in range(2):
        with psii.Steerer(m, {0: v}, coef=1.0, noise_std=0.5, seed=42):
            outs.append(m(torch.zeros(1, 2, 8)).clone())
    assert torch.allclose(outs[0], outs[1])  # same seed -> identical noise
    with psii.Steerer(m, {0: v}, coef=1.0, noise_std=0.5, seed=43):
        other = m(torch.zeros(1, 2, 8))
    assert not torch.allclose(outs[0], other)  # different seed -> different noise


def test_sum_per_layer_merges_same_layer():
    a, b = torch.ones(4), torch.full((4,), 2.0)
    per = psii.sum_per_layer([(3, a), (3, b), (1, a)])
    assert torch.allclose(per[3], torch.full((4,), 3.0))
    assert torch.allclose(per[1], a)


def test_psii_condition_requires_transformers_backend():
    cond = conditions.get("psii_demographic")
    assert cond.psii and cond.profile
    ctrl = conditions.get("demographic_zero_shot")
    assert ctrl.profile and not ctrl.psii

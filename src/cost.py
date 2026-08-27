"""Token / time / dollar accounting for a run.

Every model call in a run — expert reflections, expert routing, and the
predictions themselves — appends one record to runs/{run_id}/cost.jsonl.
The ledger is append-only and survives resumes, so a run that was restarted
five times still reports its true total.

Dollars come from config.yaml:

    cost:
      gpu_hourly_usd: 0.40          # what the rented GPU actually costs per hour
      api_usd_per_mtok_in: null     # set these two instead for a hosted API model
      api_usd_per_mtok_out: null

GPU cost is billed on wall-clock (that is how rentals bill); API cost is billed
on tokens. If both are configured, both are reported and `usd` is their sum.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass

STAGES = ("reflect", "route", "predict")


@dataclass(frozen=True)
class Gen:
    """One model completion, with the token counts the backend actually saw."""

    text: str
    prompt_tokens: int
    completion_tokens: int


class CostLedger:
    def __init__(self, run_dir: pathlib.Path, pricing: dict | None = None):
        self.path = pathlib.Path(run_dir) / "cost.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        pricing = pricing or {}
        self.gpu_hourly = pricing.get("gpu_hourly_usd")
        self.in_per_mtok = pricing.get("api_usd_per_mtok_in")
        self.out_per_mtok = pricing.get("api_usd_per_mtok_out")

    def add(self, stage: str, gens: list[Gen], seconds: float) -> None:
        """Record one batch. `seconds` is wall-clock for the whole batch."""
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage!r}")
        if not gens:
            return
        with open(self.path, "a") as f:
            f.write(
                json.dumps(
                    {
                        "stage": stage,
                        "calls": len(gens),
                        "prompt_tokens": sum(g.prompt_tokens for g in gens),
                        "completion_tokens": sum(g.completion_tokens for g in gens),
                        "seconds": round(seconds, 3),
                    }
                )
                + "\n"
            )

    # -- reporting ---------------------------------------------------------

    def _records(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        with open(self.path) as f:
            for line in f:
                if line.strip():
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass  # torn line from an interrupted write
        return out

    def _usd(self, seconds: float, prompt_tokens: int, completion_tokens: int) -> dict:
        gpu = seconds / 3600 * self.gpu_hourly if self.gpu_hourly else None
        api = None
        if self.in_per_mtok is not None or self.out_per_mtok is not None:
            api = (prompt_tokens / 1e6) * (self.in_per_mtok or 0) + (completion_tokens / 1e6) * (
                self.out_per_mtok or 0
            )
        total = None if gpu is None and api is None else (gpu or 0) + (api or 0)
        return {
            "gpu_usd": None if gpu is None else round(gpu, 4),
            "api_usd": None if api is None else round(api, 4),
            "usd": None if total is None else round(total, 4),
        }

    def rollup(self, n_personas: int | None = None, full_n: int = 2058) -> dict:
        recs = self._records()
        by_stage: dict[str, dict] = {}
        for r in recs:
            s = by_stage.setdefault(
                r["stage"], {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}
            )
            for k in ("calls", "prompt_tokens", "completion_tokens", "seconds"):
                s[k] += r[k]
        for s in by_stage.values():
            s["seconds"] = round(s["seconds"], 1)
            s.update(self._usd(s["seconds"], s["prompt_tokens"], s["completion_tokens"]))

        tot = {
            k: sum(s[k] for s in by_stage.values())
            for k in ("calls", "prompt_tokens", "completion_tokens", "seconds")
        }
        tot["seconds"] = round(tot["seconds"], 1)
        tot["gpu_hours"] = round(tot["seconds"] / 3600, 3)
        tot.update(self._usd(tot["seconds"], tot["prompt_tokens"], tot["completion_tokens"]))

        out = {
            "pricing": {
                "gpu_hourly_usd": self.gpu_hourly,
                "api_usd_per_mtok_in": self.in_per_mtok,
                "api_usd_per_mtok_out": self.out_per_mtok,
            },
            "by_stage": by_stage,
            "total": tot,
        }
        if n_personas:
            per = {k: tot[k] / n_personas for k in ("calls", "prompt_tokens", "completion_tokens", "seconds")}
            out["per_persona"] = {k: round(v, 3) for k, v in per.items()}
            out["per_persona"].update(
                self._usd(per["seconds"], per["prompt_tokens"], per["completion_tokens"])
            )
            # Straight-line projection to the full sample. Honest for the
            # predict stage (linear in personas); reflections are linear too.
            # It does NOT model a larger batch running at a better GPU
            # utilisation, so treat it as an upper estimate.
            scale = full_n / n_personas
            out["projected_full_sample"] = {"n": full_n, **{k: round(v * scale, 1) for k, v in per.items()}}
            out["projected_full_sample"].update(
                self._usd(per["seconds"] * scale, per["prompt_tokens"] * scale, per["completion_tokens"] * scale)
            )
            out["projected_full_sample"]["gpu_hours"] = round(per["seconds"] * scale / 3600, 2)
        return out

    def write_summary(self, n_personas: int | None = None) -> dict:
        roll = self.rollup(n_personas)
        (self.path.parent / "cost.json").write_text(json.dumps(roll, indent=2))
        return roll

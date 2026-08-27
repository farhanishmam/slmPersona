# Session handoff note

**Update 2026-08-24 (Mac): rich self-report grounding is BUILT, not yet run on GPU.**

- New method (`--condition rich_self_report_grounding_summary|_text`) implements
  Park et al. 2024 (arXiv:2411.10109): 4 expert reflections/persona (cached in
  `reflections/`), per-item expert routing (122 calls, cached in `routing/`),
  grounded CoT prediction (512 tok). Ablations: `_nocot`, `_noreflect`.
  Zero-shot conditions unchanged — `render_for_condition` on the legacy variants
  is byte-identical to the pilot (test-covered), and the new CoT-aware parser
  re-parses both committed pilot runs IDENTICALLY (all 9,392 rows each).
- Cost metering: every call lands in `runs/{run_id}/cost.jsonl`; set
  `cost.gpu_hourly_usd` in config.yaml on the rented box to get dollars in the
  report, `cost.json`, and the results table.
- Ladder table in the teammate's schema: `scripts/results_table.py`
  (`--random` once, then `--add <run_id> --model-name "Qwen3-4B" --parameters 4B`).
  Estimators validated against her Uniform Random row (human 0.817317 exact).
- 47 tests green, grader gate re-passes. Mock smoke:
  `python -m src.run --condition rich_self_report_grounding_summary --backend mock --limit-personas 2 --limit-items 8`.
- On a rented Linux GPU box use `--backend vllm` (prefix caching covers the
  persona AND persona+notes prefixes; worklist sorts items by routed expert
  within persona for exactly this reason). To run the Qwen ladder:
  `--model Qwen/Qwen3-4B` etc.; reflections/routing caches are keyed by model.
- Decision to make before the full ladder: whether to also reproduce the
  teammate's `empty_persona_zero_shot` rows in THIS harness as a
  cross-harness gate (her exact prompt wording is not in this repo).

**Update 2026-08-13 (Windows GPU box, RTX 5070 Ti): the pilot is DONE.** The original
Mac session note is preserved at the bottom.

## Current state

- Grader gate PASSED on this machine (81.73 / 71.71 / 59.27), 20/20 tests green.
- Pilot (100 personas x ~92 answered items, greedy, per-question calls):
  - `persona_summary` -> **65.06%** (parse rate 100%), run `llama-3.2-3b-instruct_persona_summary_20260812`
  - `persona_text`    -> **64.27%** (worst-case 64.08%, parse 99.96%), run `llama-3.2-3b-instruct_persona_text_20260812`
  - matched random 59.5 / matched human retest 82.0.
- **Pre-registered decision rule: 64.27% >= 63% -> proceed to full 2,058 + model ladder.**
- Headline scientific note: at 3B, summaries slightly BEAT full 35K transcripts (frontier
  gained +3.7 from text). Discrete-choice items collapse under text personas (48.6% vs
  55.9%); `prob matching vs. max` falls to 22% (below binary chance) — inspect before the
  full run. Full report: `results/llama-3.2-3b-instruct_persona_text_20260812/report.md`
  (includes environment notes + deviations).
- `runs/` and `results/` for both pilot runs are committed in this repo (4.5 MB total);
  `data/` is regenerated via `scripts/fetch_data.py` + `python -m src.data`.

## Windows GPU box specifics (read before running here)

- No vLLM on native Windows -> use `--backend transformers_cached` (persona-prefix KV cache,
  verified output-identical to naive full prefill; see `scripts/verify_cached_backend.py`).
- Weights: `unsloth/Llama-3.2-3B-Instruct` mirror via `--model` (gated meta repo needs an HF
  token this box doesn't have; mirror verified faithful — see report env notes).
- Always run with `PYTHONUTF8=1`; launch long runs with `python -u`; on resume across
  midnight pass `--run-id <original>`. Env: `.venv` (Py 3.12.13, torch 2.11.0+cu128,
  transformers 5.15.0).
- Timing on this card: summary run ~15 min; text run ~9 h (~4 s/item at 35K ctx).
  Full 2,058 text run would be ~7 days GPU time; summary ~5 h. 16 GB caps bf16 + 35K ctx
  at ~4-5B params for the ladder.

## Next steps

1. Inspect `prob matching vs. max` failures in the text run (`results/.../parsed.csv`).
2. Decide ladder vs full-2,058 (see timings above), then run.

---

*Original note (Mac, 2026-08-12):* the conversation that built this pipeline lives on the
Mac (`~/Desktop/Algoverse/Persona`), session `75352159-9a8f-4403-9c9d-1905be9c518d`
(`claude --resume <id>`). Grader gate had passed there; the pilot itself ran here.

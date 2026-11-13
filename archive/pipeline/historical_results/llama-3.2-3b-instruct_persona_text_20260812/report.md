# Pilot report — `llama-3.2-3b-instruct_persona_text_20260812`

Model `unsloth/Llama-3.2-3B-Instruct` · variant `persona_text` · backend `transformers_cached` · temp 0.0 · max_new_tokens 64 · 100 personas · 9392 calls

## 1. Headline accuracy vs anchors

| measure | accuracy |
|---|---|
| **this run — unparseable dropped (authors' protocol)** | **64.27%** |
| this run — unparseable scored worst-case | 64.08% |
| human retest, same pids & mask | 81.99% |
| seeded random, same pids & mask | 59.51% |
| random (paper) | 59.17% |
| GPT-4.1-mini text (paper) | 71.72% |
| human retest (paper) | 81.72% |

![per-person distribution](per_person_hist.png)

## 2. Parse failures

Parse rate: **100.0%** — status counts: `{'parsed': 9388, 'out_of_range': 4}`.

| item class | parse rate |
|---|---|
| discrete-choice | 100.0% |
| numeric-estimate | 99.5% |
| rating-scale | 100.0% |

## 3. Accuracy by task (17 tasks, authors' grouping)

| task | accuracy (dropped) |
|---|---|
| anchoring and adjustment | 84.44% |
| outcome bias | 83.50% |
| base rate | 81.98% |
| less is more | 79.33% |
| WTA/WTP-Thaler | 78.33% |
| myside | 75.80% |
| omission | 74.33% |
| conjunction problem (Linda) | 70.73% |
| framing problem | 68.80% |
| sunk cost fallacy | 67.34% |
| false consensus | 67.23% |
| pricing | 59.40% |
| non-separability of risks and benefits | 54.87% |
| absolute vs. relative savings | 46.00% |
| Allais | 43.00% |
| denominator neglect | 35.00% |
| prob matching vs. max | 22.03% |

| item class | accuracy (dropped) |
|---|---|
| discrete-choice | 48.55% |
| numeric-estimate | 77.27% |
| rating-scale | 68.24% |

## 4. Accuracy by persona token-length quartile

| quartile   |   n |   mean_tokens |   acc_dropped |   parse_rate |
|:-----------|----:|--------------:|--------------:|-------------:|
| Q1 (short) |  25 |         35013 |         61.92 |        100   |
| Q2         |  25 |         35127 |         65.08 |        100   |
| Q3         |  25 |         35197 |         65.85 |         99.9 |
| Q4 (long)  |  25 |         35323 |         64.22 |        100   |

![token quartiles](token_quartiles.png)

## 4b. Cross-variant comparison (context-length confound preview)

| run | variant | headline (dropped) | worst-case | parse rate |
|---|---|---|---|---|
| `llama-3.2-3b-instruct_persona_text_20260812` | persona_text | 64.27% | 64.08% | 100.0% |
| `llama-3.2-3b-instruct_persona_summary_20260812` | persona_summary | 65.06% | 65.06% | 100.0% |

Frontier gap between variants was ~3.7 pts (71.72 text vs 68.02 summary). If the 3B gap is much larger and text-variant accuracy falls with persona length (section 4) while summary does not, that is the context-length effect.

## 5. Decision rule (pre-registered)

Text-variant accuracy is **64.27%** → ≥ 63% → meaningful signal above random: proceed to full 2,058 + model ladder.

## 6. Deviations from the Toubia protocol

- Per-question calls instead of Toubia's block-per-call JSON protocol.
- Minimal answer-format contract (option number / bare number) instead of their JSON schema.
- Matrix rows asked individually rather than as a full grid.
- Anchoring items: the unscored anchor question is asked in the same call and both answers are elicited; only the estimate is graded.
- Persona token counts use tiktoken cl100k_base (approximation of the Llama tokenizer).
- Pilot personas are a simple seeded random sample (no stratification variable was specified).
- Backend/decoding as configured: `transformers_cached`, temperature 0, greedy.

## 7. Environment notes (this run)

- Weights: `unsloth/Llama-3.2-3B-Instruct`, a non-gated mirror of the gated `meta-llama` repo (no HF token
  on this machine). Architecture config, generation config (incl. eos list) and chat template verified
  identical to the official release before use.
- Hardware/backend: RTX 5070 Ti 16 GB on native Windows (vLLM has no Windows wheels). The
  `transformers_cached` backend re-implements vLLM-style persona-prefix KV caching (chunked prefill,
  1024 tokens/chunk); verified output-identical to naive full prefill on summary-length and
  truncated-text prompts, and chunk-size self-consistent (1024 vs 2048) at full ~35K length.
- Attention kernels: the text run forced cuDNN SDPA priority (`sdpa_kernel(..., set_priority=True)`;
  Windows torch wheels lack flash attention and default dispatch falls back to fp32 math). The summary
  run used default dispatch. Both compute exact attention; bf16 kernel-schedule differences can in
  principle flip greedy near-ties on rare items — the same property as vLLM's prefix caching.
- The text run was interrupted once (~00:50, host-side outage) and resumed from the append-only
  `raw.jsonl` (6,964 calls preserved); run_id pinned across the date change via `--run-id`.
- Software: Python 3.12.13, torch 2.11.0+cu128, transformers 5.15.0, `PYTHONUTF8=1` on all invocations.

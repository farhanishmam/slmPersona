"""Size of the PSII injection next to the model's own hidden states.

A pre-run check for the PSII smoke test. For each person and a few of their
real PSII prompts (demographic profile + Jay's v6 question renderer, exactly as
src/run.py builds them), the script:

1. runs one forward pass without steering and reads the norm of the hidden
   state at every injection layer (the tensor that psii.Steerer adds to);
2. compares it with that person's injection, coef x the sum of the layer's
   vectors, and with the expected noise norm, noise_std x sqrt(hidden size);
3. runs the same prompt with the Steerer armed and checks that every hidden
   state and the logits stay finite (float16 overflow), and whether the
   next-token choice changes.

The hidden-state norm is the median over prompt tokens without the first one
(Qwen3's first token carries very large "attention sink" activations).

Jay's 8B reference (vector-steering branch, block 17, vector norm 2.40 x alpha,
notebook 03 cell 7): alpha 4 is about 12-15% of the hidden-state norm and
passed his format gate; alpha 8 is about 23-30% and failed it.

    python methods/psii/scripts/psii_injection_ratio.py --model Qwen/Qwen3-8B --pids 12,34 \\
        --out results/psii_smoke/qwen3-8b_injection.json
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import pathlib
import statistics
import sys

import yaml

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT))

from src import provenance, prompts_v6, psii  # noqa: E402

# Jay's measured vector / hidden-state ratios at Qwen3-8B block 17 (prompt tokens)
JAY_REFERENCE = {"alpha_4_ratio": 0.116, "alpha_4_format_gate": "passed",
                 "alpha_8_ratio": 0.232, "alpha_8_format_gate": "failed"}


def pick_prompts(n_requests: int, k: int) -> list[int]:
    """k request positions spread evenly over one person's request list."""
    if k >= n_requests:
        return list(range(n_requests))
    return sorted({round(i * (n_requests - 1) / (k - 1)) for i in range(k)}) if k > 1 else [0]


def person_prompts(requests, pid: int, profile: str, k: int) -> list[tuple[object, str, str]]:
    """(request row, system, user) for k of one person's v6 requests, built as src/run.py builds them."""
    mine = requests[requests.pid == pid].sort_values("request_order").reset_index(drop=True)
    out = []
    for pos in pick_prompts(len(mine), k):
        req = mine.iloc[pos]
        system, user = prompts_v6.render(profile, json.loads(req.question_json), req.context_text)
        out.append((req, system, user))
    return out


def layer_summary(records: list[dict]) -> dict:
    """records: one dict per (person, prompt, layer) -> per-layer medians and maxima."""
    out = {}
    for layer in sorted({r["layer"] for r in records}):
        rows = [r for r in records if r["layer"] == layer]
        ratio = [r["injection_norm"] / r["hidden_norm"] for r in rows]
        total = [math.hypot(r["injection_norm"], r["noise_norm"]) / r["hidden_norm"] for r in rows]
        out[str(layer)] = {
            "n": len(rows),
            "hidden_norm_median": statistics.median(r["hidden_norm"] for r in rows),
            "injection_norm_median": statistics.median(r["injection_norm"] for r in rows),
            "noise_norm": rows[0]["noise_norm"],
            "injection_ratio_median": statistics.median(ratio),
            "injection_ratio_max": max(ratio),
            "injection_plus_noise_ratio_median": statistics.median(total),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pids", required=True, help="comma-separated pids (use the dev cohort)")
    ap.add_argument("--prompts-per-person", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch

    from src import backends
    from src.run import build_v6_worklist

    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    model_short = args.model.split("/")[-1].lower()
    revision = (cfg.get("model_revisions") or {}).get(args.model)
    pcfg = cfg.get("psii", {})
    coef = pcfg.get("coef", 2.0)
    noise_std = pcfg.get("noise_std", {}).get(model_short, pcfg.get("noise_std", {}).get("default", 0.3))
    seed_base = pcfg.get("seed", 1042)

    pids = [int(p) for p in args.pids.split(",")]
    demo = psii.load_demographics()
    options = psii.load_attribute_options()
    requests = build_v6_worklist(pids, None)
    tcfg = dict(cfg.get("transformers") or {})
    backend = backends.TransformersBackend(args.model, 0, 0, revision=revision, **tcfg)
    model, tok = backend.model, backend.tok
    hidden = model.config.hidden_size
    noise_norm = noise_std * math.sqrt(hidden)
    layers = model.model.layers

    records, checks = [], []
    for pid in pids:
        per_layer = psii.sum_per_layer(psii.load_persona_steering(model_short, demo.loc[pid]))
        profile = psii.render_profile(demo.loc[pid], options)
        for req, system, user in person_prompts(requests, pid, profile, args.prompts_per_person):
            enc = tok.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                add_generation_prompt=True, return_tensors="pt", enable_thinking=False,
            )
            ids = (enc if hasattr(enc, "shape") else enc["input_ids"]).to(backend.device)

            def capture(store):
                def hook(_m, _i, out):
                    t = out[0] if isinstance(out, tuple) else out
                    store.append(t.detach().float())
                return hook

            plain, steered = {li: [] for li in per_layer}, {li: [] for li in per_layer}
            with torch.no_grad():
                hs = [layers[li].register_forward_hook(capture(plain[li])) for li in per_layer]
                logits0 = model(ids).logits[0, -1].float()
                for h in hs:
                    h.remove()
                with psii.Steerer(model, per_layer, coef, noise_std, seed_base + pid):
                    # registered after the Steerer's hooks, so they see the steered states
                    hs = [layers[li].register_forward_hook(capture(steered[li])) for li in per_layer]
                    logits1 = model(ids).logits[0, -1].float()
                    for h in hs:
                        h.remove()
            for li, vec in per_layer.items():
                norms = plain[li][0][0, 1:].norm(dim=-1)
                records.append({"pid": pid, "qid": req.qid, "question_type": req.question_type, "layer": li,
                                "hidden_norm": float(norms.median()),
                                "injection_norm": coef * float(vec.float().norm()), "noise_norm": noise_norm})
            checks.append({
                "pid": pid, "qid": req.qid, "question_type": req.question_type, "prompt_tokens": int(ids.shape[1]),
                "steered_hidden_finite": all(bool(torch.isfinite(steered[li][0]).all()) for li in per_layer),
                "steered_logits_finite": bool(torch.isfinite(logits1).all()),
                "next_token_changed": int(logits0.argmax()) != int(logits1.argmax()),
            })
            print(f"pid={pid} {req.qid} ({req.question_type}): {int(ids.shape[1])} tokens, "
                  f"finite={checks[-1]['steered_logits_finite']}, next token changed={checks[-1]['next_token_changed']}",
                  flush=True)

    summary = layer_summary(records)
    report = {
        "model": args.model, "revision": revision, "model_short": model_short, "hidden_size": hidden,
        "dtype": tcfg.get("dtype"), "coef": coef, "noise_std": noise_std, "seed_base": seed_base,
        "vector_bank_sha256": psii.bank_digest(model_short), "pids": pids,
        "prompts_per_person": args.prompts_per_person,
        "layers": summary,
        "n_prompts": len(checks),
        "nonfinite_prompts": sum(not (c["steered_hidden_finite"] and c["steered_logits_finite"]) for c in checks),
        "next_token_changed_rate": sum(c["next_token_changed"] for c in checks) / max(len(checks), 1),
        "jay_reference": JAY_REFERENCE,
        "gpu": provenance.gpu_info(),
        "packages": {n: importlib.metadata.version(n) for n in ("torch", "transformers")},
        "prompts": checks,
        "records": records,
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n{args.model}: coef {coef}, noise_std {noise_std} (noise norm {noise_norm:.1f})")
    print("layer  hidden-norm  injection-norm  injection/hidden (median, max)  +noise/hidden")
    for li, s in summary.items():
        print(f"{li:>5}  {s['hidden_norm_median']:11.1f}  {s['injection_norm_median']:14.1f}  "
              f"{s['injection_ratio_median']:8.1%} {s['injection_ratio_max']:8.1%}"
              f"               {s['injection_plus_noise_ratio_median']:8.1%}")
    print(f"non-finite prompts: {report['nonfinite_prompts']}/{len(checks)}; "
          f"next token changed: {report['next_token_changed_rate']:.0%}")
    print(f"Jay (8B block 17): alpha 4 = {JAY_REFERENCE['alpha_4_ratio']:.0%} passed his format gate; "
          f"alpha 8 = {JAY_REFERENCE['alpha_8_ratio']:.0%} failed it. Written: {out}")


if __name__ == "__main__":
    main()

"""Build PSII demographic vectors for one model (paper Sec 3.1.2).

For every attribute value: 8 role-instruction probe prompts are answered by the
model; hidden states at the attribute's tier layer are mean-pooled over the
RESPONSE tokens per probe. The demographic vector is

    d_{k,j} = mean over value-j probes  -  marginal mean over all values of k

computed at the attribute's tier layer only (their vector files carry one
layer per attribute; run.sh assigns exactly one injection layer each).

    python methods/psii/scripts/build_psii_vectors.py --model Qwen/Qwen3-4B [--device cuda]

Writes psii_vectors/{model_short}/{attr}_{value}.pt  ({layer_idx: tensor}),
plus meta.json with the layer map and build config. Idempotent per attribute:
existing complete attributes are skipped. ~90 minutes on a laptop for a small
model; minutes on a GPU box. Greedy decoding, fixed probes -> deterministic.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import yaml

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT))
from src import psii

RESPONSE_TOKENS = 64


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--attrs", default=None, help="comma-separated subset (default: all)")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    model_short = (cfg["model"]["short"] if args.model == cfg["model"]["hf_id"]
                   else args.model.split("/")[-1].lower())
    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.bfloat16 if device == "cuda" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    model.eval()
    n_layers = model.config.num_hidden_layers

    options = psii.load_attribute_options()
    out_dir = psii.vectors_dir(model_short)
    out_dir.mkdir(parents=True, exist_ok=True)

    attrs = args.attrs.split(",") if args.attrs else list(psii.ATTRIBUTES)
    layer_map = {}
    for attr in attrs:
        spec = psii.ATTRIBUTES[attr]
        layer_idx = psii.tier_layer(spec["tier"], n_layers)
        layer_map[attr] = layer_idx
        n_vals = len(options[attr])
        if all(psii.vector_path(model_short, attr, v + 1).exists() for v in range(n_vals)):
            print(f"{attr}: all {n_vals} vectors exist, skip")
            continue

        # mean response representation per value at the tier layer
        means = []
        for j in range(n_vals):
            label = options[attr][j]
            reps = []
            for probe in psii.PROBES:
                system, user = psii.render_role(attr, label, probe)
                enc = tok.apply_chat_template(
                    [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    add_generation_prompt=True, return_tensors="pt", enable_thinking=False,
                )
                ids = (enc if hasattr(enc, "shape") else enc["input_ids"]).to(device)
                with torch.no_grad():
                    gen = model.generate(ids, max_new_tokens=RESPONSE_TOKENS,
                                         do_sample=False, pad_token_id=tok.eos_token_id)
                    # hidden states of the full sequence incl. response
                    hs = model(gen, output_hidden_states=True).hidden_states
                # hidden_states[l+1] is the output of decoder layer l
                resp = hs[layer_idx + 1][0, ids.shape[1]:, :]
                if resp.shape[0] == 0:
                    resp = hs[layer_idx + 1][0, -1:, :]
                reps.append(resp.float().mean(dim=0).cpu())
            means.append(torch.stack(reps).mean(dim=0))
            print(f"{attr} [{j + 1}/{n_vals}] {label[:40]!r} ok")

        marginal = torch.stack(means).mean(dim=0)
        for j, m in enumerate(means):
            d = (m - marginal)
            torch.save({layer_idx: d}, psii.vector_path(model_short, attr, j + 1))
        print(f"{attr}: wrote {n_vals} vectors (layer {layer_idx})")

    (out_dir / "meta.json").write_text(json.dumps(
        {"model": args.model, "model_short": model_short, "n_layers": n_layers,
         "layer_map": layer_map, "n_probes": len(psii.PROBES),
         "response_tokens": RESPONSE_TOKENS, "tier_fracs": psii.TIER_FRACS},
        indent=2))
    print(f"done -> {out_dir}")


if __name__ == "__main__":
    main()

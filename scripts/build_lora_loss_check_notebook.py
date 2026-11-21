"""Build the Colab notebook for the LoRA support-loss check.

The notebook embeds scripts/lora_loss_check.py byte for byte (with its SHA-256),
runs on top of the campaign's frozen source archive, and never launches,
prepares or recovers the campaign itself.

    python scripts/build_lora_loss_check_notebook.py
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "lora_loss_check.py"
OUT = ROOT / "notebooks" / "colab" / "twin2k_lora_loss_check.ipynb"
SOURCE_ID = "79ed913f80aa601b1e7db996679bfa2f08b28a1a92df6ef3b04bb356e9b8ced9"
ARCHIVE_SHA256 = "98d5759cdd71e263b45785c5fe9d752fff56304217676bb49789edfc0f9142e9"

INTRO = """# LoRA support-loss check (positive control)

Did each personal adapter learn something about its own person that carries over to
questions it never trained on? For each of the 200 registered people this notebook scores
their 25 held-out support questions under the base model, their own adapter, and 10
strangers' adapters (the registered benchmark donor plus 9 fixed extras), using only
questions neither adapter trained on. No benchmark question and no grader is involved.

**Run this in a separate Colab runtime, never the one running the campaign.**
It only reads the campaign folder and writes to `lora-loss-check-001/` beside it.
It does not launch, prepare or recover the campaign.

Order: cells 1-3 once per runtime, then 4 (dry run), 5 (smoke: 5 people, checks only that
each own-adapter loss reproduces the loss recorded at training time), 6 (all 200; safe to
re-run after a disconnect, it resumes), 7 (summary).

A bfloat16 GPU is required (A100, L4 or H100). Run a model size only after all 200 of its
adapters are finished; the script validates every adapter first and stops otherwise.

**Pre-registered reading** (fixed before any outcome): the primary number is the mean over
people of (stranger loss - own loss) on clean questions, with a 95% participant bootstrap
interval (10,000 replicates, seed 42). Lower bound above 0: own adapters learned something
person-specific that transfers. Interval spanning 0: no detectable person-specific transfer.
If any person's own-adapter loss misses the recorded training loss by more than 0.01, no
reading is made.
"""

CONFIG = f"""# 1. Settings. Change MODEL only after that size's 200 adapters are finished.
from pathlib import Path
MODEL = "Qwen/Qwen3-0.6B"
STUDY = "lora-final-paper-holdout-n200-001"
DRIVE_ROOT = Path("/content/drive/MyDrive/twin2k-lora")
OUTPUT = DRIVE_ROOT / "lora-loss-check-001" / MODEL.split("/")[-1]
SMOKE_PARTICIPANTS = 5
EXPECTED_SOURCE_ID = "{SOURCE_ID}"
EXPECTED_ARCHIVE_SHA256 = "{ARCHIVE_SHA256}"
"""

SOURCE = """# 2. Refuse the campaign runtime, mount Drive, verify the frozen source, add the loss-check script.
import base64, hashlib, io, json, os, subprocess, sys, zipfile
from pathlib import PurePosixPath

if subprocess.run(["pgrep", "-f", "src.lora_final"], capture_output=True).returncode == 0:
    raise RuntimeError("This runtime is running the LoRA campaign. Open a separate runtime for the loss check.")
from google.colab import drive
drive.mount("/content/drive")
CAMPAIGN_DIR = DRIVE_ROOT / STUDY
if not (CAMPAIGN_DIR / "final_protocol.json").is_file():
    raise FileNotFoundError(f"Campaign not found: {CAMPAIGN_DIR}")
out, camp = OUTPUT.resolve(), CAMPAIGN_DIR.resolve()
if out == camp or camp in out.parents or out in camp.parents:
    raise ValueError("OUTPUT must be outside the campaign folder")

data = (CAMPAIGN_DIR / "source.zip").read_bytes()  # read only
if hashlib.sha256(data).hexdigest() != EXPECTED_ARCHIVE_SHA256:
    raise ValueError("Campaign source archive differs from the reviewed archive")
REPO = Path("/content/losscheck-src") / EXPECTED_SOURCE_ID  # local disk, not Drive
with zipfile.ZipFile(io.BytesIO(data)) as archive:
    manifest = json.loads(archive.read("SOURCE_MANIFEST.json"))
    files = manifest["files"]
    if hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() != EXPECTED_SOURCE_ID:
        raise ValueError("Source identity mismatch")
    for name, digest in files.items():
        path = PurePosixPath(name)
        content = archive.read(name)
        if path.is_absolute() or ".." in path.parts or hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Invalid source archive entry: {name}")
        target = REPO / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

SCRIPT_SHA256 = "__SCRIPT_SHA256__"
script = base64.b64decode("__SCRIPT_B64__", validate=True)
if hashlib.sha256(script).hexdigest() != SCRIPT_SHA256:
    raise ValueError("Embedded loss-check script hash mismatch")
(REPO / "scripts").mkdir(exist_ok=True)
(REPO / "scripts" / "lora_loss_check.py").write_bytes(script)
print("Frozen source", EXPECTED_SOURCE_ID[:12], "| loss-check script", SCRIPT_SHA256[:12])
print("Campaign (read only):", CAMPAIGN_DIR)
print("Output:", OUTPUT)
"""

ENVIRONMENT = """# 3. The campaign's pinned packages in a private environment; require a bfloat16 GPU.
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "uv==0.11.19"], check=True)
VENV = Path("/content/venv-losscheck")
PY = str(VENV / "bin/python")
if not Path(PY).exists():
    subprocess.run([sys.executable, "-m", "uv", "venv", str(VENV), "--python", "3.11.15"], check=True)
subprocess.run([sys.executable, "-m", "uv", "pip", "install", "--python", PY,
                "-r", str(REPO / "requirements-lora.txt")], check=True)
subprocess.run([sys.executable, "-m", "uv", "pip", "check", "--python", PY], check=True)
ENV = dict(os.environ, HF_HOME="/content/hf-losscheck", TOKENIZERS_PARALLELISM="false")
subprocess.run([PY, "-c", "import torch, transformers, peft; "
                "assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'Need a bfloat16 GPU'; "
                "print(torch.cuda.get_device_name(0), torch.__version__, transformers.__version__, peft.__version__)"],
               env=ENV, check=True)

def run(*args):
    from collections import deque
    tail = deque(maxlen=40)
    with subprocess.Popen([PY, "-u", *map(str, args)], cwd=REPO, env=ENV,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as child:
        for line in child.stdout:
            print(line, end="", flush=True)
            tail.append(line)
        if child.wait():
            raise RuntimeError("Loss check failed. Last output:\\n" + "".join(tail))

COMMON = ["scripts/lora_loss_check.py", "--campaign", CAMPAIGN_DIR, "--model", MODEL, "--output", OUTPUT]
"""

DRY_RUN = """# 4. Dry run: verify the bundle, donor map and all 200 adapters; load no model; write nothing.
run(*COMMON, "--dry-run")
"""

SMOKE = """# 5. Smoke test on a few people. Every line must say "ok" (own-adapter loss reproduces the
# loss recorded at training time). If any line says MISMATCH, stop and report it.
run(*COMMON, "--limit", SMOKE_PARTICIPANTS)
"""

FULL = """# 6. All 200 people. Resumes from saved people after a disconnect (re-run cells 1-3 first).
run(*COMMON)
"""

SUMMARY = """# 7. Summary.
summary = json.loads((OUTPUT / "summary.json").read_text())
print(json.dumps({"integrity_gate": summary["integrity_gate"], "primary": summary["primary"],
                  "secondary": summary["secondary"]}, indent=2))
"""


def cell(kind: str, text: str) -> dict:
    lines = text.splitlines(keepends=True)
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}


def build() -> Path:
    script = SCRIPT.read_bytes()
    source = (SOURCE.replace("__SCRIPT_SHA256__", hashlib.sha256(script).hexdigest())
              .replace("__SCRIPT_B64__", base64.b64encode(script).decode()))
    notebook = {
        "cells": [cell("markdown", INTRO), cell("code", CONFIG), cell("code", source), cell("code", ENVIRONMENT),
                  cell("code", DRY_RUN), cell("code", SMOKE), cell("code", FULL), cell("code", SUMMARY)],
        "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                     "kernelspec": {"display_name": "Python 3", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 0,
    }
    OUT.write_text(json.dumps(notebook, indent=1) + "\n")
    return OUT


if __name__ == "__main__":
    print("Wrote", build())

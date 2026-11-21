"""Build the 0.6B/1.7B notebook without modifying the completed 4B/8B launcher."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import build_lora_loss_check_sequence_notebook as previous

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks/colab/twin2k_lora_loss_check_06b_17b_20261119.ipynb"
INSTALL = ROOT / "notebooks/colab/lora_loss_check_small_install_20261119.py"
SCRIPTS = ("lora_loss_check.py", "lora_loss_check_preflight_v2.py", "lora_loss_check_small_sequence.py")


def adapt(text):
    for old, new in (("Qwen3-4B", "Qwen3-0.6B"), ("Qwen3-8B", "Qwen3-1.7B"),
                     ("4b-8b", "06b-17b"), ("20261118", "20261119"),
                     ("lora_loss_check_sequence.py", "lora_loss_check_small_sequence.py")):
        text = text.replace(old, new)
    return text


def build():
    payload = {}
    for name in SCRIPTS:
        data = (ROOT / "scripts" / name).read_bytes()
        payload[name] = {"sha256": hashlib.sha256(data).hexdigest(),
                         "base64": base64.b64encode(data).decode()}
    intro = adapt(previous.INTRO).replace("25 held-out support questions", "25 held-out support QuestionIDs")
    intro = intro.replace("including the 8B hardware\nmigration", "against the frozen campaign records")
    intro += ("\nThis smaller-model extension was launched after seeing the completed 4B/8B loss\n"
              "results. It preserves the same loss calculation, participant splits, stranger\n"
              "assignments and interpretation rules. Multiple example rows may share one\n"
              "QuestionID; all occurrences stay in the same train/validation split.\n")
    config, source = adapt(previous.CONFIG), adapt(previous.SOURCE)
    source = source.replace("__PAYLOAD__", repr(payload))
    environment = adapt(previous.ENVIRONMENT).replace(
        '"lora_loss_check.py", "lora_loss_check_small_sequence.py"}',
        '"lora_loss_check.py", "lora_loss_check_small_sequence.py", "lora_loss_check_sequence.py"}')
    launch, progress, summary = map(adapt, (previous.LAUNCH, previous.PROGRESS, previous.SUMMARY))
    sources = [intro, config, source, environment, launch, progress, summary]
    for index, content in enumerate(sources[1:], 1):
        compile(content, f"small-loss-cell-{index}", "exec")
    notebook = {"cells": [previous.cell("markdown" if i == 0 else "code", s, i)
                           for i, s in enumerate(sources)],
                "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100"},
                             "kernelspec": {"display_name": "Python 3", "name": "python3"},
                             "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
    OUT.write_text(json.dumps(notebook, indent=1) + "\n")
    # Optional deployment into the already-mounted idle diagnostic runtime.
    install_source = source.replace('from google.colab import drive\ndrive.mount("/content/drive")',
        'if not Path("/content/drive/MyDrive").is_dir():\n'
        '    raise RuntimeError("Mount Google Drive in Colab before using this installer")')
    installer = config + "\n" + install_source
    compile(installer, str(INSTALL), "exec")
    INSTALL.write_text(installer)
    return OUT


if __name__ == "__main__":
    print(build())

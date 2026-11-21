"""Build a self-contained Colab launcher for the 4B/8B support-loss diagnostic."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks/colab/twin2k_lora_loss_check_4b_8b_20261118.ipynb"
SCRIPTS = ("lora_loss_check.py", "lora_loss_check_preflight.py", "lora_loss_check_sequence.py")

INTRO = """# Support-loss diagnostic: Qwen3-4B and Qwen3-8B

This **post hoc diagnostic** asks whether personal adapters assign higher probability
to their own person's unseen support answers than stranger adapters do. It uses the
same 200 people, 25 held-out support questions, and 10 fixed stranger adapters per
person. The primary comparison uses only questions neither adapter trained on.
It does not retrain models or generate benchmark responses.

Run cells 1–3 to prepare a dedicated A100 runtime, then cell 4 to launch.
The runner verifies both models' adapter provenance, including the 8B hardware
migration, then runs a five-person reproduction check before each full analysis.
Every own-adapter loss must reproduce its saved training validation loss within
0.01; a failed gate stops the sequence and prevents an accepted interpretation.
The existing scoring script and its statistical design remain unchanged.

Results are saved outside the original campaign, after every person. Repeating
setup and launch resumes compatible saved results. The launch cell supervises a
real running process; Colab's runtime lifetime and compute-unit limits still apply.
No background process can survive deletion of its runtime.
Interrupting the supervision cell leaves the detached diagnostic running; rerun
the launch cell to reattach. Do not start another GPU job in this runtime.

This checks support-answer likelihood, not benchmark accuracy. The primary estimate
is mean(stranger loss − own loss), with the existing 10,000-draw participant bootstrap
(seed 42). Positive values favor the own adapter. The two model estimates will be
reported separately; pointwise intervals are not multiplicity-adjusted.
"""

CONFIG = '''# 1. Fixed diagnostic paths. Original campaign is read only.
from pathlib import Path
DRIVE_ROOT = Path("/content/drive/MyDrive/twin2k-lora")
CAMPAIGN = DRIVE_ROOT / "lora-final-paper-holdout-n200-001"
OUTPUT = DRIVE_ROOT / "lora-loss-check-4b-8b-20261118"
SOURCE_ID = "79ed913f80aa601b1e7db996679bfa2f08b28a1a92df6ef3b04bb356e9b8ced9"
ARCHIVE_SHA256 = "98d5759cdd71e263b45785c5fe9d752fff56304217676bb49789edfc0f9142e9"
REPO = Path("/content/losscheck-4b-8b-src") / SOURCE_ID
PID_RECORD = Path("/content/losscheck-4b-8b-process.json")
print("Models: Qwen3-4B, then Qwen3-8B; 200 people each")
print("Output:", OUTPUT)
'''

SOURCE = '''# 2. Mount Drive and verify every frozen source byte before installing the diagnostic.
import base64, hashlib, io, json, os, subprocess, sys, zipfile
from pathlib import PurePosixPath
from google.colab import drive
drive.mount("/content/drive")
data = (CAMPAIGN / "source.zip").read_bytes()
if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA256:
    raise ValueError("Frozen source archive hash mismatch")
out, camp = OUTPUT.resolve(), CAMPAIGN.resolve()
if out == camp or camp in out.parents or out in camp.parents:
    raise ValueError("Diagnostic output must be outside the original campaign")
with zipfile.ZipFile(io.BytesIO(data)) as archive:
    manifest_bytes = archive.read("SOURCE_MANIFEST.json")
    manifest = json.loads(manifest_bytes)
    if hashlib.sha256(json.dumps(manifest["files"], sort_keys=True).encode()).hexdigest() != SOURCE_ID:
        raise ValueError("Frozen source identity mismatch")
    for name, digest in manifest["files"].items():
        relative = PurePosixPath(name)
        target = REPO / name
        content = archive.read(name)
        if (relative.is_absolute() or ".." in relative.parts or target.is_symlink()
                or not target.resolve().is_relative_to(REPO.resolve())
                or hashlib.sha256(content).hexdigest() != digest):
            raise ValueError(f"Invalid frozen source entry: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.read_bytes() != content:
            raise ValueError(f"Local frozen source differs: {name}")
        target.write_bytes(content)
    (REPO / "SOURCE_MANIFEST.json").write_bytes(manifest_bytes)
PAYLOAD = __PAYLOAD__
for name, record in PAYLOAD.items():
    content = base64.b64decode(record["base64"], validate=True)
    if hashlib.sha256(content).hexdigest() != record["sha256"]:
        raise ValueError(f"Diagnostic script hash mismatch: {name}")
    target = REPO / "scripts" / name
    target.parent.mkdir(exist_ok=True)
    if target.exists() and target.read_bytes() != content:
        raise ValueError(f"Existing diagnostic code differs: {name}")
    target.write_bytes(content)
print("Verified frozen source:", SOURCE_ID)
print("Diagnostic script hashes:", {k: v["sha256"] for k, v in PAYLOAD.items()})
'''

ENVIRONMENT = '''# 3. Use the campaign's pinned Python/packages and an A100 with at least 40GB.
VENV = Path("/content/venv-losscheck-4b-8b")
PY = str(VENV / "bin/python")
conflicting_targets = {"src.lora_final", "src.lora_train", "src.lora_eval", "src.lora_development",
                       "lora_a10080_resume.py", "lora_a10080_eval.py",
                       "lora_loss_check.py", "lora_loss_check_sequence.py"}
for proc in Path("/proc").iterdir():
    if not proc.name.isdigit() or int(proc.name) == os.getpid():
        continue
    try:
        argv = [part.decode() for part in (proc / "cmdline").read_bytes().split(b"\\0") if part]
    except (FileNotFoundError, ProcessLookupError):
        continue
    if argv and Path(argv[0]).name.startswith("python") and "-c" not in argv:
        if argv[0] == PY or any(Path(arg).name in conflicting_targets for arg in argv[1:]):
            raise RuntimeError(f"Active worker PID {proc.name}; do not reinstall packages. Use cell 4 to reattach.")
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "uv==0.11.19"], check=True)
if not Path(PY).exists():
    subprocess.run([sys.executable, "-m", "uv", "venv", str(VENV), "--python", "3.11.15"], check=True)
subprocess.run([sys.executable, "-m", "uv", "pip", "install", "--python", PY,
                "-r", str(REPO / "requirements-lora.txt")], check=True)
subprocess.run([sys.executable, "-m", "uv", "pip", "check", "--python", PY], check=True)
ENV = dict(os.environ, HF_HOME="/content/hf-losscheck", TOKENIZERS_PARALLELISM="false",
           PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
subprocess.run([PY, "-c", "import torch; "
    "assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'Need BF16 GPU'; "
    "p=torch.cuda.get_device_properties(0); "
    "assert 'A100' in p.name and p.total_memory >= 39 * 1024**3, 'Select an A100 runtime'; "
    "print(p.name, round(p.total_memory / 1024**3, 1), 'GiB')"], env=ENV, check=True)
print("Pinned environment ready. Cell 4 launches only the loss diagnostic.")
'''

LAUNCH = '''# 4. Launch/resume the gated sequence and supervise it while it works.
import time
COMMAND = [PY, "-u", str(REPO / "scripts/lora_loss_check_sequence.py"),
           "--campaign", str(CAMPAIGN), "--output", str(OUTPUT)]
boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()

def runner_active(record):
    if record.get("boot_id") != boot_id or record.get("command") != COMMAND:
        return False
    try:
        raw = Path(f"/proc/{int(record['pid'])}/cmdline").read_bytes()
        return [p.decode() for p in raw.split(b"\\0") if p] == COMMAND
    except (FileNotFoundError, KeyError, ValueError):
        return False

record = json.loads(PID_RECORD.read_text()) if PID_RECORD.is_file() else {}
child = None
if not runner_active(record):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "launcher.log").open("a", buffering=1) as log:
        child = subprocess.Popen(COMMAND, cwd=REPO, env=ENV, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    record = {"pid": child.pid, "boot_id": boot_id, "command": COMMAND}
    PID_RECORD.write_text(json.dumps(record))
print("Diagnostic PID:", record["pid"], "| progress:", OUTPUT / "sequence_status.json", flush=True)
last_status = None
while runner_active(record):
    path = OUTPUT / "sequence_status.json"
    if path.is_file():
        current = path.read_text()
        if current != last_status:
            print(current, flush=True)
            last_status = current
    time.sleep(30)  # supervises actual computation; does not prevent Colab runtime expiry
if child is not None:
    child.wait()
status_path = OUTPUT / "sequence_status.json"
status = json.loads(status_path.read_text()) if status_path.is_file() else {}
print(json.dumps(status, indent=2))
if (status.get("status") != "complete" or status.get("pid") != record["pid"]
        or (child is not None and child.returncode != 0)):
    print((OUTPUT / "launcher.log").read_text()[-12000:])
    raise RuntimeError("Diagnostic stopped before completion. Inspect the error before resuming.")
print("Both model diagnostics completed and passed their reproduction gates.")
'''

PROGRESS = '''# 5. Read progress once (interrupt the supervision cell first if it is still running).
import json
from pathlib import Path
OUTPUT = Path("/content/drive/MyDrive/twin2k-lora/lora-loss-check-4b-8b-20261118")
for relative in ("sequence_status.json", "Qwen3-4B/status.json", "Qwen3-8B/status.json"):
    path = OUTPUT / relative
    print(relative, path.read_text() if path.is_file() else "not started")
log = OUTPUT / "launcher.log"
if log.is_file():
    with log.open("rb") as stream:
        stream.seek(0, 2)
        stream.seek(max(0, stream.tell() - 12000))
        print(stream.read().decode("utf-8", errors="replace"))
'''

SUMMARY = '''# 6. Read accepted completed summaries only.
import hashlib
for name in ("Qwen3-4B", "Qwen3-8B"):
    folder = OUTPUT / name
    gate_path = folder / "sequence_full_gate.json"
    if not gate_path.is_file():
        print(name, "not yet accepted/completed")
        continue
    gate = json.loads(gate_path.read_text())
    summary = json.loads((folder / "summary.json").read_text())
    identity = json.loads((folder / "identity.json").read_text())
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if (not gate.get("passed") or not gate.get("complete") or gate.get("n_checked") != 200
            or not summary["integrity_gate"]["passed"] or summary.get("identity_sha256") != identity_hash):
        raise RuntimeError(f"{name}: no interpretation; integrity gate failed")
    print(name, json.dumps({k: summary[k] for k in ("integrity_gate", "primary", "secondary")}, indent=2))
'''


def cell(kind, source, index):
    value = {"cell_type": kind, "metadata": {"id": f"loss-sequence-{index}"},
             "source": source.splitlines(keepends=True)}
    if kind == "code":
        value.update(execution_count=None, outputs=[])
    return value


def build():
    payload = {}
    for name in SCRIPTS:
        content = (ROOT / "scripts" / name).read_bytes()
        payload[name] = {"sha256": hashlib.sha256(content).hexdigest(),
                         "base64": base64.b64encode(content).decode()}
    source = SOURCE.replace("__PAYLOAD__", repr(payload))
    sources = [INTRO, CONFIG, source, ENVIRONMENT, LAUNCH, PROGRESS, SUMMARY]
    for index, content in enumerate(sources[1:], 1):
        compile(content, f"cell-{index}", "exec")
    notebook = {"cells": [cell("markdown" if i == 0 else "code", s, i) for i, s in enumerate(sources)],
                "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100"},
                             "kernelspec": {"display_name": "Python 3", "name": "python3"},
                             "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
    OUT.write_text(json.dumps(notebook, indent=1) + "\n")
    return OUT


if __name__ == "__main__":
    print(build())

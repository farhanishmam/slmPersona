# 7. Loss diagnostic extension: 0.6B then 1.7B, 200 people each.
# Reuse the verified, idle A100 runtime and its pinned environment.
from pathlib import Path
import hashlib, json, os, subprocess
installer = Path("/content/drive/MyDrive/twin2k-lora/lora_loss_check_small_install_20261119.py")
installer_bytes = installer.read_bytes()
if hashlib.sha256(installer_bytes).hexdigest() != "8a957e5961ab7551c8aa317ac9da1b358f3c244ec68bcde2d7ed21b8b356c40b":
    raise ValueError("Small-model installer hash mismatch")
exec(compile(installer_bytes, str(installer), "exec"), globals())
PY = "/content/venv-losscheck-4b-8b/bin/python"
if not Path(PY).is_file():
    raise RuntimeError("Pinned environment unavailable; open the standalone 0.6B/1.7B resume notebook")
ENV = dict(os.environ, HF_HOME="/content/hf-losscheck", TOKENIZERS_PARALLELISM="false",
           PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
subprocess.run([PY, "-c", "import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(0))"], env=ENV, check=True)

# 4. Launch/resume the gated sequence and supervise it while it works.
import time
COMMAND = [PY, "-u", str(REPO / "scripts/lora_loss_check_small_sequence.py"),
           "--campaign", str(CAMPAIGN), "--output", str(OUTPUT)]
boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()

def runner_active(record):
    if record.get("boot_id") != boot_id or record.get("command") != COMMAND:
        return False
    try:
        raw = Path(f"/proc/{int(record['pid'])}/cmdline").read_bytes()
        return [p.decode() for p in raw.split(b"\0") if p] == COMMAND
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

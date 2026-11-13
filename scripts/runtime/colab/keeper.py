# @title twin2k campaign keeper
# Starts the campaign driver (if it is not already running) as a detached process,
# then keeps this kernel busy until the driver ends, so the Colab session stays active.
import os, pathlib, subprocess, time

ROOT = pathlib.Path("/content/campaign")
LOGS = ROOT / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
PIDF = LOGS / "driver.pid"
ARGS = ["python3", "/content/colab_campaign.py", "--root", str(ROOT),
        "--stages", "setup", "full", "tables", "summary",
        "--models", "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"]


def running(pid):
    try:
        stat = pathlib.Path(f"/proc/{pid}/stat").read_text()
        cmd = pathlib.Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    return stat.rsplit(")", 1)[-1].split()[0] != "Z" and b"colab_campaign.py" in cmd


proc = None
pid = int(PIDF.read_text()) if PIDF.exists() else None
if pid is None or not running(pid):
    log = open(LOGS / "campaign.log", "a")
    proc = subprocess.Popen(ARGS, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd="/content")
    pid = proc.pid
    PIDF.write_text(str(pid))
    print("started driver", pid, flush=True)
else:
    print("driver already running", pid, flush=True)
while (proc.poll() is None) if proc else running(pid):
    time.sleep(60)
print("driver finished:", proc.returncode if proc else "see campaign.log", flush=True)

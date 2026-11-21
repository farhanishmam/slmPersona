"""Package the external, audited A10080 continuation without changing frozen src."""
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("lora_a10080_resume.py", "lora_a10080_eval.py", "lora_a10080_verify.py")


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Original notebook does not contain exactly one audited setup replacement")
    return source.replace(old, new, 1)


def main():
    buffer = io.BytesIO()
    hashes = {}
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in NAMES:
            data = (ROOT / "scripts" / name).read_bytes()
            hashes[name] = hashlib.sha256(data).hexdigest()
            record = zipfile.ZipInfo(name, (2026, 11, 14, 0, 0, 0))
            record.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(record, data)
    data = buffer.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    payload = ROOT / "notebooks/colab/lora_a10080_payload_20261114.zip"
    original = json.loads((ROOT / "notebooks/colab/twin2k_lora_final_resume_20261110.ipynb").read_text())
    codes = [''.join(c['source']) for c in original['cells'] if c['cell_type'] == 'code']
    setup = replace_once(codes[3], "# 4. Restore the pinned training environment and require the registered GPU.",
        "# 4. Restore pinned packages and verify the approved A10080 migration runtime.")
    setup = replace_once(setup, 'values[0][0] != EXPECTED_GPU or int(values[0][1]) != 40960',
        'values[0] != ("NVIDIA A100-SXM4-80GB", "81920", "580.82.07")')
    setup = replace_once(setup, 'f"Expected one {EXPECTED_GPU} with 40960MiB; found {values}"',
        'f"Expected approved A10080GB migration hardware and driver; found {values}"')
    installer = f'''# 5. Install separately hashed migration code outside the frozen source tree.
MIGRATION_DIR = CAMPAIGN_DIR / "hardware_migrations/a100-40gb-to-80gb-20261114"
MIGRATION_PAYLOAD_SHA256 = {digest!r}
MIGRATION_SCRIPT_SHA256 = {hashes!r}
payload_path = MIGRATION_DIR / "payload.zip"
payload_bytes = payload_path.read_bytes() if payload_path.is_file() else base64.b64decode({base64.b64encode(data).decode()!r}, validate=True)
if hashlib.sha256(payload_bytes).hexdigest() != MIGRATION_PAYLOAD_SHA256:
    raise ValueError("Migration package bytes changed")
freeze_bytes(payload_path, payload_bytes)
with zipfile.ZipFile(io.BytesIO(payload_bytes)) as archive:
    if sorted(archive.namelist()) != sorted(MIGRATION_SCRIPT_SHA256):
        raise ValueError("Unexpected migration package files")
    for name, digest in MIGRATION_SCRIPT_SHA256.items():
        content = archive.read(name)
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError("Migration script checksum mismatch: " + name)
        freeze_bytes(MIGRATION_DIR / "code" / name, content)
MIGRATION_SCRIPT = MIGRATION_DIR / "code/lora_a10080_resume.py"
print("Verified separate migration code:", MIGRATION_SCRIPT)
'''
    # The UI installer reads an uploaded payload instead of pasting its base64.
    ui_installer = installer.replace(f'base64.b64decode({base64.b64encode(data).decode()!r}, validate=True)',
                                    'Path("/content/lora_a10080_payload_20261114.zip").read_bytes()')
    launch = '''# 6. Resume once; audit all saved artifacts before any training or evaluation.
import fcntl, tempfile, time
if not (TRAIN_ENABLED and EVAL_ENABLED and RESUME and SUPERVISE):
    raise RuntimeError("This migration launch requires TRAIN_ENABLED, EVAL_ENABLED, RESUME and SUPERVISE to be enabled")
lock_path = Path(tempfile.gettempdir()) / ("lora-final-" + hashlib.sha256(str(CAMPAIGN_DIR.resolve()).encode()).hexdigest() + ".lock")
with lock_path.open("a") as probe:
    try:
        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("A campaign runner is already active; no duplicate launched")
    fcntl.flock(probe, fcntl.LOCK_UN)
old_process = globals().get("_migration_process")
if old_process is not None and old_process.poll() is None:
    raise RuntimeError("The migration process is already active")
for name, digest in MIGRATION_SCRIPT_SHA256.items():
    if hashlib.sha256((MIGRATION_DIR / "code" / name).read_bytes()).hexdigest() != digest:
        raise ValueError("Migration code changed after installation")
MIGRATION_LOG = MIGRATION_DIR / "runner.log"
command = [PY, "-u", str(MIGRATION_SCRIPT), "--repo", str(REPO), "--campaign", str(CAMPAIGN_DIR), "--max-wall-hours", str(MAX_WALL_HOURS)]
with MIGRATION_LOG.open("a", buffering=1) as stream:
    _migration_process = subprocess.Popen(command, cwd=REPO, stdin=subprocess.DEVNULL,
        stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
        env=dict(os.environ, TOKENIZERS_PARALLELISM="false"))
launch_record = {"pid": _migration_process.pid, "launched_at": datetime.now(timezone.utc).isoformat(),
    "command": command, "source_id": source_id, "hardware_migration_code": MIGRATION_SCRIPT_SHA256, "log": str(MIGRATION_LOG)}
(MIGRATION_DIR / "runner_launch.json").write_text(json.dumps(launch_record, indent=2) + "\\n")
print("Started hardware-migration runner:", _migration_process.pid, flush=True)
print("First stage: verify original755 fits and three completed evaluations. No completed fit is retrained.", flush=True)
print("Log:", MIGRATION_LOG, flush=True)
while True:
    try:
        returncode = _migration_process.wait(timeout=60)
        break
    except subprocess.TimeoutExpired:
        state_path = MIGRATION_DIR / "runner_status.json"
        state = json.loads(state_path.read_text()) if state_path.is_file() else {"status": "starting"}
        print(datetime.now(timezone.utc).isoformat(), json.dumps(state, sort_keys=True), flush=True)
        if MIGRATION_LOG.is_file():
            with MIGRATION_LOG.open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                stream.seek(max(0, stream.tell() - 6000))
                tail = stream.read().decode(errors="replace").splitlines()[-3:]
            print("\\n".join(tail), flush=True)
if returncode:
    raise RuntimeError(f"Migration runner exited{ returncode }; inspect { MIGRATION_LOG }. Saved artifacts are preserved.")
print("Runner stopped:", (MIGRATION_DIR / "runner_status.json").read_text())
'''
    intro = '''# Resume the frozen final campaign on an A10080GB

This supplement records the approved hardware change. Original source, study
protocol, cohort, hyperparameters,155 completed8B adapters and the three earlier
model evaluations remain unchanged. It verifies all755 completed fits and the
three completed evaluations before training the remaining45. New fits use the
unchanged frozen training CLI; all8B matched generation conditions use the80GB
GPU and an audited compatibility overlay. Original per-artifact GPU provenance
is preserved. Ten-hour invocation budget, exact-source checks and duplicate
runner protection remain enabled. Run cells1–6 in order on the80GB runtime.
'''
    def cell(kind, source):
        result = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == "code":
            result.update(outputs=[], execution_count=None)
        return result
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100"},
                             "kernelspec": {"display_name": "Python3", "name": "python3"}},
                "cells": [cell("markdown", intro), *[cell("code", x) for x in [*codes[:3], setup, installer, launch]]]}
    for index, generated in enumerate(notebook["cells"]):
        if generated["cell_type"] == "code":
            compile("".join(generated["source"]), f"a10080-notebook-cell-{index}", "exec")
    compile(ui_installer, "a10080-ui-install-cell", "exec")
    compile(launch, "a10080-ui-launch-cell", "exec")
    out = ROOT / "notebooks/colab/twin2k_lora_a10080_resume_20261114.ipynb"
    payload.write_bytes(data)
    out.write_text(json.dumps(notebook, indent=1) + "\n")
    (ROOT / "notebooks/colab/lora_a10080_install_cell.py").write_text(ui_installer)
    (ROOT / "notebooks/colab/lora_a10080_launch_cell.py").write_text(launch)
    print(json.dumps({"payload": str(payload), "bytes": len(data), "sha256": digest,
                      "script_sha256": hashes, "notebook": str(out)}, indent=2))


if __name__ == "__main__":
    main()

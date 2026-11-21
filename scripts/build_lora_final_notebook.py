"""Build the final LoRA Colab notebook from a reviewed, immutable source archive.

This builder does not package source or start compute. Run package_lora_colab.py
only after source review, then supply that archive here. Participant manifests
remain outside the source archive and are embedded with their exact byte hashes.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parents[1]
STUDY = "lora-final-paper-holdout-n200-001"
INPUT_NAMES = ("cohort.json", "development_protocol.json", "layer_selection_cohort_n200_seed42.json")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_archive(data: bytes) -> dict:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        manifest = json.loads(archive.read("SOURCE_MANIFEST.json"))
        expected = manifest["files"]
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != set(expected) | {"SOURCE_MANIFEST.json"}:
            raise ValueError("Source archive inventory mismatch")
        required = {"src/lora_final.py", "src/lora_train.py", "src/lora_data.py", "src/lora_eval.py", "requirements-lora.txt"}
        if not required <= set(expected):
            raise ValueError(f"Final campaign source is missing: {sorted(required - set(expected))}")
        for name, digest in expected.items():
            path = PurePosixPath(name)
            if (path.is_absolute() or path.as_posix() != name or ".." in path.parts or "\\" in name
                    or not re.fullmatch(r"[a-f0-9]{64}", digest)
                    or sha256(archive.read(name)) != digest):
                raise ValueError(f"Invalid source archive entry: {name}")
        calculated = sha256(json.dumps(expected, sort_keys=True).encode())
        if manifest["source_id"] != calculated:
            raise ValueError("Source manifest ID does not match its file hashes")
        return manifest


def code_cell(source: str, identifier: str) -> dict:
    source = textwrap.dedent(source).strip() + "\n"
    compile(source, identifier, "exec")
    return {"cell_type": "code", "execution_count": None, "id": identifier,
            "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True)}


def markdown_cell(source: str, identifier: str) -> dict:
    source = textwrap.dedent(source).strip() + "\n"
    return {"cell_type": "markdown", "id": identifier, "metadata": {},
            "source": source.splitlines(keepends=True)}


def build(archive_path: Path, input_dir: Path) -> dict:
    archive_bytes = archive_path.read_bytes()
    source_manifest = verify_archive(archive_bytes)
    inputs = {name: (input_dir / name).read_bytes() for name in INPUT_NAMES}
    cohort = json.loads(inputs["cohort.json"])
    development = json.loads(inputs["development_protocol.json"])
    paper = json.loads(inputs["layer_selection_cohort_n200_seed42.json"])
    pids = cohort["evaluation_pids"]
    if (cohort["study"] != STUDY or len(pids) != 200 or len(set(pids)) != 200
            or set(pids) & set(cohort["excluded_pids"])
            or not set(pids) <= set(cohort["eligible_pids"])
            or cohort["conditions"] != ["empty", "personal", "shuffled"]
            or cohort["selection_uses_benchmark_outcomes"] is not False):
        raise ValueError("Final cohort identity, membership or conditions differ")
    if cohort["development_protocol_sha256"] != sha256(inputs["development_protocol.json"]):
        raise ValueError("Development protocol bytes do not match the cohort provenance")
    if cohort["paper_cohort_file_sha256"] != sha256(inputs["layer_selection_cohort_n200_seed42.json"]):
        raise ValueError("Paper cohort bytes do not match the cohort provenance")
    if cohort["paper_cohort_payload_sha256"] != paper["payload_sha256_without_hash_field"]:
        raise ValueError("Paper cohort payload identity differs")
    if cohort["dataset_manifest_sha256"] != development["bundle_sha256"]:
        raise ValueError("Development bundle identity differs")

    cells = [markdown_cell("""
        # Final 200-person LoRA evaluation

        This campaign uses one frozen sample of 200 people from the paper holdout,
        excluding Jay's development cohort and every recorded LoRA tuning participant.
        It trains a personal adapter for each person on each of four Qwen3 model sizes,
        then compares the unadapted base, own adapter, and a fixed stranger adapter
        with the frozen v6 grader. There are 800 personal fits in total.

        The selected recipes use three epochs: learning rate 0.0002 for 0.6B and
        0.0004 for 1.7B, 4B, and 8B. The runner independently verifies these choices
        against the completed development sweep before preparing the final campaign.
        This is a supervised LoRA extension and a 200-person subset evaluation,
        not the paper's original zero-shot or full 1,858-person evaluation.

        Run all cells on an A100 40GB runtime. The launch cell waits for the actual
        worker and reports real saved progress. Colab Pro does not guarantee execution
        after closing the client; Pro+ background execution remains subject to Colab
        runtime limits and compute-unit availability. Each invocation has a ten-hour
        work budget. Completed fits and generated responses are saved in Drive.
        Never restart an already active runner. Inspect an interruption before
        explicitly enabling RESUME; no partial artifacts are silently discarded.
    """, "final-introduction"), code_cell(f"""
        # 1. Approved final campaign configuration.
        from pathlib import Path
        STUDY = {STUDY!r}
        DRIVE_ROOT = Path("/content/drive/MyDrive/twin2k-lora")
        PARTICIPANTS = 200
        EXPECTED_GPU = "NVIDIA A100-SXM4-40GB"
        MAX_WALL_HOURS = 10
        TRAIN_ENABLED = True
        EVAL_ENABLED = True
        RESUME = False  # Enable only after inspecting the interruption.
        SUPERVISE = True  # Wait for the real worker; do not leave notebook execution idle.
    """, "final-config")]
    encoded_inputs = {name: {"sha256": sha256(raw), "b64": base64.b64encode(raw).decode("ascii")}
                      for name, raw in inputs.items()}
    embedded = ("# 2. Verified source snapshot and frozen input manifests.\n"
                f"EXPECTED_SOURCE_ID = {source_manifest['source_id']!r}\n"
                f"EXPECTED_ARCHIVE_SHA256 = {sha256(archive_bytes)!r}\n"
                f"EMBEDDED_SOURCE_ZIP_B64 = {base64.b64encode(archive_bytes).decode('ascii')!r}\n"
                f"EMBEDDED_INPUTS = {encoded_inputs!r}\n")
    cells.append(code_cell(embedded, "final-packaged-inputs"))
    cells.append(code_cell("""
        # 3. Mount Drive, verify every source byte, and persist immutable inputs.
        import base64, hashlib, io, json, math, os, re, subprocess, sys, zipfile
        from datetime import datetime, timezone
        from pathlib import PurePosixPath
        from google.colab import drive

        if STUDY != "lora-final-paper-holdout-n200-001" or PARTICIPANTS != 200:
            raise ValueError("This notebook is registered for the fixed final 200-person campaign")
        if not math.isfinite(MAX_WALL_HOURS) or MAX_WALL_HOURS <= 0:
            raise ValueError("Time budget must be positive and finite")
        drive.mount("/content/drive")
        CAMPAIGN_DIR = DRIVE_ROOT / STUDY
        ARCHIVE = CAMPAIGN_DIR / "source.zip"
        data = ARCHIVE.read_bytes() if ARCHIVE.is_file() else base64.b64decode(EMBEDDED_SOURCE_ZIP_B64, validate=True)
        if hashlib.sha256(data).hexdigest() != EXPECTED_ARCHIVE_SHA256:
            raise ValueError("Saved source archive differs from the reviewed archive")
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            source_manifest = json.loads(archive.read("SOURCE_MANIFEST.json"))
            expected = source_manifest["files"]
            names = archive.namelist()
            if len(names) != len(set(names)) or set(names) != set(expected) | {"SOURCE_MANIFEST.json"}:
                raise ValueError("Source archive inventory mismatch")
            for name, digest in expected.items():
                path = PurePosixPath(name)
                if path.is_absolute() or path.as_posix() != name or ".." in path.parts or "\\\\" in name or hashlib.sha256(archive.read(name)).hexdigest() != digest:
                    raise ValueError(f"Invalid source archive entry: {name}")
            source_id = hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
            if source_id != EXPECTED_SOURCE_ID or source_manifest["source_id"] != source_id:
                raise ValueError("Source identity mismatch")
            REPO = Path("/content/slmPersona-lora") / source_id
            REPO.mkdir(parents=True, exist_ok=True)
            for name in names:
                target = REPO / name
                content = archive.read(name)
                if target.is_symlink() or (target.exists() and target.read_bytes() != content):
                    raise ValueError(f"Existing source differs: {target}; inspect before continuing")
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(content)

        def freeze_bytes(path, content):
            path = Path(path)
            if path.is_symlink():
                raise ValueError(f"Frozen file cannot be a symbolic link: {path}")
            if path.exists():
                if path.read_bytes() != content:
                    raise ValueError(f"Frozen file changed: {path}")
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".partial")
            if temporary.is_symlink():
                raise ValueError(f"Unexpected partial symbolic link: {temporary}")
            if temporary.exists() and temporary.read_bytes() != content:
                raise ValueError(f"Unexpected partial file: {temporary}")
            temporary.write_bytes(content)
            temporary.replace(path)

        freeze_bytes(ARCHIVE, data)
        INPUT_DIR = CAMPAIGN_DIR / "inputs"
        for name, record in EMBEDDED_INPUTS.items():
            content = base64.b64decode(record["b64"], validate=True)
            if hashlib.sha256(content).hexdigest() != record["sha256"]:
                raise ValueError(f"Embedded input hash mismatch: {name}")
            freeze_bytes(INPUT_DIR / name, content)
        COHORT = INPUT_DIR / "cohort.json"
        DEVELOPMENT_PROTOCOL = INPUT_DIR / "development_protocol.json"
        settings = {"study": STUDY, "participants": PARTICIPANTS, "source_id": source_id,
                    "source_archive_sha256": EXPECTED_ARCHIVE_SHA256,
                    "input_sha256": {name: record["sha256"] for name, record in EMBEDDED_INPUTS.items()},
                    "expected_gpu": EXPECTED_GPU, "conditions": ["empty", "personal", "shuffled"],
                    "benchmark_evaluation_enabled": True}
        freeze_bytes(CAMPAIGN_DIR / "notebook_config.json", (json.dumps(settings, indent=2, sort_keys=True) + "\\n").encode())
        print("Verified final source:", source_id)
        print("Campaign:", CAMPAIGN_DIR)
        print("Frozen evaluation participants:", len(json.loads(COHORT.read_text())["evaluation_pids"]))
    """, "final-restore"))
    cells.append(code_cell("""
        # 4. Restore the pinned training environment and require the registered GPU.
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "uv==0.11.19"], check=True)
        VENV = Path("/content/venv-lora") / source_id
        PY = str(VENV / "bin/python")
        if not Path(PY).exists():
            subprocess.run([sys.executable, "-m", "uv", "venv", str(VENV), "--python", "3.11.15"], check=True)
        subprocess.run([sys.executable, "-m", "uv", "pip", "install", "--python", PY,
                        "-r", str(REPO / "requirements-lora.txt")], check=True)
        subprocess.run([sys.executable, "-m", "uv", "pip", "check", "--python", PY], check=True)
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

        def run(*args):
            from collections import deque
            tail = deque(maxlen=40)
            with subprocess.Popen([PY, "-u", *map(str, args)], cwd=REPO,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as child:
                for line in child.stdout:
                    print(line, end="", flush=True)
                    tail.append(line)
                returncode = child.wait()
            if returncode:
                raise RuntimeError(f"Command failed (exit {returncode}). Last output:\\n" + "".join(tail))

        def require_gpu():
            rows = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                            "--format=csv,noheader,nounits"], text=True).splitlines()
            values = [tuple(field.strip() for field in row.split(",")) for row in rows]
            if len(values) != 1 or values[0][0] != EXPECTED_GPU or int(values[0][1]) != 40960:
                raise RuntimeError(f"Expected one {EXPECTED_GPU} with 40960MiB; found {values}")
            print("GPU:", values[0], flush=True)

        import fcntl, tempfile
        LOCK_PATH = Path(tempfile.gettempdir()) / ("lora-final-" + hashlib.sha256(str(CAMPAIGN_DIR.resolve()).encode()).hexdigest() + ".lock")
        def runner_active():
            with LOCK_PATH.open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return True
                fcntl.flock(lock, fcntl.LOCK_UN)
            return False

        def file_hash(path):
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()

        RUNNER_ARGS = ["-m", "src.lora_final", "--drive-root", str(DRIVE_ROOT),
                       "--study", STUDY, "--cohort", str(COHORT),
                       "--development-protocol", str(DEVELOPMENT_PROTOCOL),
                       "--max-wall-hours", str(MAX_WALL_HOURS)]
        run("-c", "import sys,torch,transformers,peft; assert sys.version_info[:3]==(3,11,15); assert torch.cuda.is_available(); print(sys.version.split()[0],torch.__version__,transformers.__version__,peft.__version__)")
        require_gpu()
    """, "final-environment"))
    cells.append(code_cell("""
        # 5. Verify data, cohort, selected recipes, tokenization and experiment identity.
        PREPARED_FINGERPRINTS = None
        if runner_active():
            print("The final runner is already active. Preparation skipped; use saved progress.")
        else:
            require_gpu()
            run(*RUNNER_ARGS, "--prepare-only")
            prepared_files = [CAMPAIGN_DIR / "cohort.json", CAMPAIGN_DIR / "personal_pids.json",
                              CAMPAIGN_DIR / "final_protocol.json", CAMPAIGN_DIR / "bundle/manifest.json",
                              CAMPAIGN_DIR / "tokenization_preflight.json"]
            PREPARED_FINGERPRINTS = {str(path): file_hash(path) for path in prepared_files}
            final_cohort = json.loads((CAMPAIGN_DIR / "cohort.json").read_text())
            final_protocol = json.loads((CAMPAIGN_DIR / "final_protocol.json").read_text())
            bundle_manifest = json.loads((CAMPAIGN_DIR / "bundle/manifest.json").read_text())
            if len(final_cohort["evaluation_pids"]) != 200 or bundle_manifest["cohort_role"] != "evaluation":
                raise ValueError("Final preparation cohort count or role differs")
            if bundle_manifest["evaluation_pids"] != final_cohort["evaluation_pids"]:
                raise ValueError("Bundle participant ordering differs from registered cohort")
            if (final_protocol["conditions"] != ["empty", "personal", "shuffled"]
                    or final_protocol["benchmark_test_evaluation_enabled"] is not True
                    or final_protocol["evaluation_pids"] != final_cohort["evaluation_pids"]
                    or final_protocol["bundle_sha256"] != file_hash(CAMPAIGN_DIR / "bundle/manifest.json")
                    or final_protocol["cohort_sha256"] != file_hash(COHORT)
                    or len(final_protocol["models"]) != 4):
                raise ValueError("Final protocol identity or conditions differ")
            print("Final preparation verified: 200 participants; 4 models; 800 personal fits.")
            print("Conditions: unadapted base, own adapter, fixed stranger adapter.")
            print("TRAIN_ENABLED =", TRAIN_ENABLED, "| EVAL_ENABLED =", EVAL_ENABLED)
    """, "final-prepare"))
    cells.append(code_cell("""
        # 6. Launch once, then supervise the actual worker until it exits.
        # Waiting for this real process does not override Colab resource limits.
        RUNNER_LOG = CAMPAIGN_DIR / "runner.log"
        complete_path = CAMPAIGN_DIR / "final_summary.json"
        completed_campaign = complete_path.is_file() and json.loads(complete_path.read_text()).get("status") == "complete"
        supervised = None
        if completed_campaign:
            print("Final campaign is already complete. No runner launched.")
        elif runner_active():
            previous = globals().get("_campaign_process")
            launch_path = CAMPAIGN_DIR / "runner_launch.json"
            launch = json.loads(launch_path.read_text()) if launch_path.is_file() else {}
            if (isinstance(previous, subprocess.Popen) and previous.poll() is None
                    and previous.pid == launch.get("pid") and launch.get("source_id") == source_id):
                supervised = previous
                print("Reattached to the existing process handle:", supervised.pid)
            else:
                print("A final runner is already active; no duplicate launched. Inspect runner.log and saved progress.")
                print("Its original process handle is unavailable in this kernel; this cell cannot wait on it.")
        elif not (TRAIN_ENABLED and EVAL_ENABLED):
            print("Training and final evaluation must both be enabled to launch this registered campaign.")
        else:
            if not PREPARED_FINGERPRINTS or any(file_hash(path) != digest for path, digest in PREPARED_FINGERPRINTS.items()):
                raise RuntimeError("Preparation is missing or changed; rerun preparation before launch")
            if not RESUME and (CAMPAIGN_DIR / "runner_launch.json").exists():
                raise RuntimeError("A previous invocation exists. Inspect its status and partial files, then explicitly set RESUME=True.")
            require_gpu()
            command = [PY, "-u", *RUNNER_ARGS, *(["--resume"] if RESUME else [])]
            with RUNNER_LOG.open("a", buffering=1) as stream:
                _campaign_process = subprocess.Popen(command, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT,
                                                     stdin=subprocess.DEVNULL, start_new_session=True,
                                                     env=dict(os.environ, TOKENIZERS_PARALLELISM="false"))
            supervised = _campaign_process
            launch = {"pid": supervised.pid, "launched_at": datetime.now(timezone.utc).isoformat(),
                      "command": command, "source_id": source_id, "log": str(RUNNER_LOG)}
            temporary = CAMPAIGN_DIR / "runner_launch.json.partial"
            temporary.write_text(json.dumps(launch, indent=2) + "\\n")
            temporary.replace(CAMPAIGN_DIR / "runner_launch.json")
            print("Launched final runner PID:", supervised.pid, flush=True)
            print("Persistent log:", RUNNER_LOG, flush=True)

        if supervised is not None and SUPERVISE:
            print("Waiting for the actual training/evaluation process. Progress below is read from Drive.", flush=True)
            try:
                while True:
                    try:
                        returncode = supervised.wait(timeout=60)
                        break
                    except subprocess.TimeoutExpired:
                        status_path = CAMPAIGN_DIR / "runner_status.json"
                        status = json.loads(status_path.read_text()) if status_path.is_file() else {"status": "preparing"}
                        print(datetime.now(timezone.utc).isoformat(), json.dumps(status, sort_keys=True), flush=True)
            except KeyboardInterrupt:
                print("Stopped supervision. The detached runner may still be active; inspect progress before restarting.", flush=True)
            else:
                status_path = CAMPAIGN_DIR / "runner_status.json"
                status = json.loads(status_path.read_text()) if status_path.is_file() else {}
                print("Runner exit:", returncode, "| final saved status:", json.dumps(status, indent=2), flush=True)
                if returncode or status.get("status") == "failed":
                    raise RuntimeError(f"Runner failed with exit {returncode}; inspect {RUNNER_LOG} and the current job log")
                if not complete_path.is_file():
                    raise RuntimeError(f"Runner exited without a final summary; inspect {RUNNER_LOG}")
                summary = json.loads(complete_path.read_text())
                print("Summary:", complete_path, "| status:", summary.get("status"))
                if summary.get("status") == "budget_limit":
                    print("This invocation reached its work budget. Saved work is preserved; inspect progress before explicitly resuming.")
                elif summary.get("status") != "complete":
                    raise RuntimeError(f"Unexpected final summary status: {summary.get('status')}; inspect {RUNNER_LOG}")
        elif supervised is not None:
            print("Supervision disabled. Keep the client connected and inspect saved progress.")
    """, "final-launch-supervise"))
    cells.append(code_cell("""
        # 7. One-shot progress reader. Use after supervision ends or is interrupted.
        def tail_text(path, lines=20, max_bytes=24000):
            path = Path(path)
            if not path.is_file():
                return "(log not created yet)"
            with path.open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                stream.seek(max(0, stream.tell() - max_bytes))
                text = stream.read().decode("utf-8", errors="replace")
            return "\\n".join(text.splitlines()[-lines:])

        active = runner_active()
        print("Runner active in this runtime:", active)
        status_path = CAMPAIGN_DIR / "runner_status.json"
        status = json.loads(status_path.read_text()) if status_path.is_file() else {}
        print(json.dumps(status, indent=2))
        progress_path = CAMPAIGN_DIR / "final_progress.json"
        if progress_path.is_file():
            progress = json.loads(progress_path.read_text())
            print("Saved progress:", json.dumps(progress[-1:] if isinstance(progress, list) else progress, indent=2))
            if isinstance(progress, list):
                print("Completed personal fits:", len(progress), "/ 800")
        log_path = Path(status.get("current_log", CAMPAIGN_DIR / "runner.log"))
        print("Log:", log_path)
        print(tail_text(log_path))
        if not active and status.get("status") == "running":
            print("Saved status is stale for this runtime. Inspect the interruption before explicitly resuming.")
    """, "final-progress"))
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "lora_campaign": {"study": STUDY, "source_id": source_manifest["source_id"],
                              "cohort_sha256": sha256(inputs["cohort.json"]) }},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "outputs" / STUDY / "inputs")
    parser.add_argument("--output", type=Path, default=ROOT / "notebooks/colab/twin2k_lora_final_n200.ipynb")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to replace {args.output}; use a fresh output name")
    notebook = build(args.archive, args.input_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook, indent=1) + "\n")
    print(json.dumps({"notebook": str(args.output.resolve()), "source_id": notebook["metadata"]["lora_campaign"]["source_id"],
                      "cells": len(notebook["cells"]), "cohort_sha256": notebook["metadata"]["lora_campaign"]["cohort_sha256"]}, indent=2))


if __name__ == "__main__":
    main()

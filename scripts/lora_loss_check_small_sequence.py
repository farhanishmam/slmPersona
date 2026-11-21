"""Run the unchanged 0.6B then 1.7B support-loss diagnostic with provenance and smoke gates.

All output is separate from the frozen final campaign. This orchestration does not
train adapters, generate benchmark answers, or change the diagnostic's design.
Run with the frozen campaign Python environment:

    python scripts/lora_loss_check_small_sequence.py --campaign CAMPAIGN --output OUTPUT [--dry-run]

The five-person smoke is cumulative on resume. Every existing result must pass
the loss-reproduction gate before more people are scored. A full-stage failure
stops the sequence before the next model; no reading is accepted from failed rows.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import lora_loss_check as loss  # noqa: E402
import lora_loss_check_preflight_v2 as preflight  # noqa: E402

MODELS = ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B")
SMOKE_PEOPLE = 5
DEFAULT_OUTPUT = "lora-loss-check-06b-17b-20261119"
CONFLICTING_MODULES = {"src.lora_final", "src.lora_train", "src.lora_eval", "src.lora_development"}
CONFLICTING_SCRIPTS = {"lora_a10080_resume.py", "lora_a10080_eval.py", "lora_loss_check.py",
                       "lora_loss_check_sequence.py", "lora_loss_check_small_sequence.py", "lora_final.py", "lora_train.py", "lora_eval.py"}


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def script_hashes():
    paths = [SCRIPT_DIR / name for name in
             ("lora_loss_check.py", "lora_loss_check_preflight_v2.py", "lora_loss_check_small_sequence.py")]
    paths += [ROOT / "SOURCE_MANIFEST.json"]
    return {str(path.relative_to(ROOT)): sha(path) for path in paths}


def python_target(argv):
    """Identify the executable Python target, never text embedded in -c or other arguments."""
    if not argv or not re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", Path(argv[0]).name):
        return None
    index = 1
    while index < len(argv):
        arg = argv[index]
        if arg == "-m":
            return ("module", argv[index + 1]) if index + 1 < len(argv) else None
        if arg in {"-c", "-", "--help", "--version"}:
            return None
        if arg in {"-W", "-X"}:
            index += 2
            continue
        if arg == "--":
            index += 1
            return ("script", Path(argv[index]).name) if index < len(argv) else None
        if not arg.startswith("-"):
            return "script", Path(arg).name
        index += 1
    return None


def conflicting_processes(proc_root=Path("/proc"), own_pid=None):
    own_pid = os.getpid() if own_pid is None else own_pid
    proc_root = Path(proc_root)
    if not proc_root.is_dir():
        raise RuntimeError("This runner requires Linux /proc to verify no conflicting GPU job is active")
    conflicts = []
    for folder in proc_root.iterdir():
        if not folder.name.isdigit() or int(folder.name) == own_pid:
            continue
        try:
            raw = (folder / "cmdline").read_bytes()
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError as error:
            raise RuntimeError(f"Cannot verify process {folder.name}") from error
        argv = [item.decode("utf-8", "replace") for item in raw.split(b"\0") if item]
        target = python_target(argv)
        if target and ((target[0] == "module" and target[1] in CONFLICTING_MODULES)
                       or (target[0] == "script" and target[1] in CONFLICTING_SCRIPTS)):
            conflicts.append({"pid": int(folder.name), "kind": target[0], "target": target[1]})
    return conflicts


def require_idle():
    conflicts = conflicting_processes()
    if conflicts:
        raise RuntimeError(f"Conflicting training/evaluation/diagnostic processes are active: {conflicts}")


@contextlib.contextmanager
def exclusive_locks(campaign, lock_dir=None):
    directory = Path(tempfile.gettempdir()) if lock_dir is None else Path(lock_dir)
    campaign_key = hashlib.sha256(str(Path(campaign).resolve()).encode()).hexdigest()
    # The second lock is also respected by the original final and hardware-migration runners.
    names = ("lora-loss-check-sequence-gpu.lock", f"lora-final-{campaign_key}.lock")
    with contextlib.ExitStack() as stack:
        for name in names:
            stream = stack.enter_context((directory / name).open("a"))
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"Another campaign or loss-check runner holds {name}") from error
        yield


def freeze(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Sequence resume identity changed: {path}")
    else:
        loss.write_json(path, value)


def no_model(*args, **kwargs):
    raise AssertionError("Identity verification must not load a model")


def loss_args(campaign, model, output, *extra):
    return ["--campaign", str(campaign), "--model", model, "--output", str(output),
            "--device", "cuda", "--strangers", str(loss.N_STRANGERS), *extra]


def initialize_output(campaign, model, output):
    """Use the original run identity check with zero new people, never a scorer.

    The Python API slices todo[:limit]; zero therefore verifies/prepares identity
    and validates saved row identities without loading any model. CLI smoke limits
    remain strictly positive. No diagnostic source is patched or monkey-patched.
    """
    args = loss.parser().parse_args(loss_args(campaign, model, output))
    args.limit = 0
    loss.run(args, scorer_factory=no_model)
    return json.loads((output / "identity.json").read_text())


def finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Non-finite or invalid {name}")
    return float(value)


def gate_rows(output, identity, minimum=0, complete=False):
    """Recompute every saved participant's integrity gate; do not trust a cached flag."""
    rows = loss.load_people(output, identity)
    if minimum and not set(identity["pids"][:minimum]).issubset(rows):
        raise ValueError(f"Smoke incomplete: expected the first {minimum} registered people")
    if complete and set(rows) != set(identity["pids"]):
        raise ValueError(f"Full diagnostic incomplete: {len(rows)}/{len(identity['pids'])}")
    differences = []
    for pid, row in rows.items():
        examples = row.get("examples", [])
        if not examples:
            raise ValueError(f"No scored examples for {pid}")
        own = [finite_number(example["own"], f"own loss for {pid}") for example in examples]
        for example in examples:
            finite_number(example["base"], f"base loss for {pid}")
        for stranger in row.get("strangers", []):
            for value in stranger["losses"]:
                if value is not None:
                    finite_number(value, f"stranger loss for {pid}")
        recorded = finite_number(row["recorded_eval_loss"], f"recorded loss for {pid}")
        expected = finite_number(identity["recorded_eval_loss"][pid], f"identity recorded loss for {pid}")
        if recorded != expected:
            raise ValueError(f"Recorded loss differs from frozen identity for {pid}")
        own_mean = sum(own) / len(own)
        difference = abs(own_mean - recorded)
        saved_mean = finite_number(row["own_full_loss"], f"saved own mean for {pid}")
        saved_diff = finite_number(row["integrity_abs_diff"], f"saved integrity difference for {pid}")
        if (not math.isclose(saved_mean, own_mean, rel_tol=0, abs_tol=1e-12)
                or not math.isclose(saved_diff, difference, rel_tol=0, abs_tol=1e-12)):
            raise ValueError(f"Saved loss aggregates do not reproduce example losses for {pid}")
        if difference > loss.INTEGRITY_TOLERANCE:
            raise ValueError(f"Integrity gate failed for {pid}: {difference} > {loss.INTEGRITY_TOLERANCE}")
        differences.append(difference)
    return {"passed": True, "n_checked": len(rows), "tolerance": loss.INTEGRITY_TOLERANCE,
            "max_abs_diff": max(differences, default=None), "complete": set(rows) == set(identity["pids"])}


def invoke_loss(arguments):
    command = [sys.executable, "-u", str(SCRIPT_DIR / "lora_loss_check.py"), *arguments]
    print("Executing:", command, flush=True)
    with subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True) as child:
        try:
            for line in child.stdout:
                print(line, end="", flush=True)
            result = child.wait()
        except BaseException:
            # Keep a notebook interruption from leaving GPU work alive after the
            # sequence has reported failure and released its runtime locks.
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=5)
            raise
    if result:
        raise RuntimeError(f"Loss-check child exited with status {result}; see sequence.log")


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        return len(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()


def run_sequence(args, *, preflight_fn=None, invoke_fn=None):
    preflight_fn = preflight.verify if preflight_fn is None else preflight_fn
    invoke_fn = invoke_loss if invoke_fn is None else invoke_fn
    campaign, output = args.campaign.resolve(), args.output.resolve()
    loss.guard_location(output, campaign)
    if campaign.name != loss.STUDY:
        raise ValueError("Expected the registered final campaign")
    expected_scripts = script_hashes()
    identity = {"schema_version": 1, "campaign": str(campaign), "models": list(MODELS),
                "smoke_people": SMOKE_PEOPLE, "device": "cuda", "strangers": loss.N_STRANGERS,
                "integrity_tolerance": loss.INTEGRITY_TOLERANCE,
                "script_sha256": expected_scripts,
                "final_protocol_sha256": sha(campaign / "final_protocol.json")}
    with exclusive_locks(campaign):
        require_idle()
        if output.exists() and not (output / "sequence_identity.json").exists():
            # A notebook may open its separate launcher log before starting us.
            if any(p.name != "launcher.log" for p in output.iterdir()):
                raise ValueError("Sequence output is nonempty without its identity; choose a fresh output")
        freeze(output / "sequence_identity.json", identity)
        with (output / "sequence.log").open("a", buffering=1) as log:
            with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
                invocation = utcnow()
                completed = []

                def status(state, **extra):
                    loss.write_json(output / "sequence_status.json", {"status": state, "pid": os.getpid(),
                                    "invocation_started_at": invocation, "updated_at": utcnow(),
                                    "models": list(MODELS), "completed_models": list(completed), **extra})

                def child(model, stage, *extra):
                    require_idle()
                    if script_hashes() != expected_scripts:
                        raise ValueError("Diagnostic source changed during sequence")
                    status("running", model=model, stage=stage)
                    invoke_fn(loss_args(campaign, model, output / loss.short_name(model), *extra))

                try:
                    for model in MODELS:
                        status("running", model=model, stage="preflight")
                        report = preflight_fn(campaign, model, repo=ROOT, check_runtime=True)
                        if report.get("status") != "passed" or not report.get("runtime_checked"):
                            raise ValueError(f"Preflight did not pass for {model}")
                        loss.write_json(output / f"preflight-{loss.short_name(model)}.json", report)
                        child(model, "dry_run", "--dry-run")
                    if args.dry_run:
                        status("dry_run_complete")
                        return
                    for model in MODELS:
                        destination = output / loss.short_name(model)
                        status("running", model=model, stage="verify_resume_identity")
                        model_identity = initialize_output(campaign, model, destination)
                        gate_rows(destination, model_identity)
                        # A valid resume may have holes (for example, a restored
                        # checkpoint). Complete the registered smoke prefix,
                        # rather than counting unrelated later participants.
                        saved = loss.load_people(destination, model_identity)
                        remaining = len(set(model_identity["pids"][:SMOKE_PEOPLE]) - set(saved))
                        if remaining:
                            child(model, "smoke", "--limit", str(remaining))
                        smoke = gate_rows(destination, model_identity, minimum=SMOKE_PEOPLE)
                        loss.write_json(destination / "sequence_smoke_gate.json", smoke)
                        status("running", model=model, stage="smoke_passed", gate=smoke)
                        child(model, "full")
                        full = gate_rows(destination, model_identity, minimum=SMOKE_PEOPLE, complete=True)
                        summary = json.loads((destination / "summary.json").read_text())
                        if (not summary.get("integrity_gate", {}).get("passed")
                                or summary.get("identity_sha256") != loss.lora_train.canonical_hash(model_identity)):
                            raise ValueError(f"Full diagnostic summary integrity or identity failed for {model}")
                        loss.write_json(destination / "sequence_full_gate.json", full)
                        completed.append(model)
                        status("running", model=model, stage="model_complete", gate=full)
                    status("complete")
                except BaseException as error:
                    status("failed", error=f"{type(error).__name__}: {error}")
                    raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, help=f"default: CAMPAIGN.parent/{DEFAULT_OUTPUT}")
    parser.add_argument("--dry-run", action="store_true", help="both provenance audits and input checks; no model")
    args = parser.parse_args(argv)
    if args.output is None:
        args.output = args.campaign.parent / DEFAULT_OUTPUT
    previous = signal.getsignal(signal.SIGTERM)

    def interrupted(signum, frame):
        # Unwind the same cleanup path as Ctrl+C: stop the model child, record
        # failure, then release the runtime locks. Default SIGTERM skips it.
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    try:
        run_sequence(args)
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()

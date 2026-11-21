# 6. Resume once; audit all saved artifacts before any training or evaluation.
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
(MIGRATION_DIR / "runner_launch.json").write_text(json.dumps(launch_record, indent=2) + "\n")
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
            print("\n".join(tail), flush=True)
if returncode:
    raise RuntimeError(f"Migration runner exited{ returncode }; inspect { MIGRATION_LOG }. Saved artifacts are preserved.")
print("Runner stopped:", (MIGRATION_DIR / "runner_status.json").read_text())

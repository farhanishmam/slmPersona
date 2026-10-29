"""Persist completed prediction batches directly to S3 before doing more work."""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlparse


class DurableResults:
    def __init__(self, run_dir: Path, uri: str | None = None, client=None):
        self.run_dir = Path(run_dir)
        self.uri = uri or os.environ.get("DURABLE_RESULTS_S3_URI")
        self.client = client
        if self.uri:
            parsed = urlparse(self.uri)
            if parsed.scheme != "s3" or not parsed.netloc:
                raise ValueError("DURABLE_RESULTS_S3_URI must be an S3 URI")
            self.bucket = parsed.netloc
            self.prefix = parsed.path.strip("/") + "/" + self.run_dir.name
            if self.client is None:
                import boto3
                from botocore.config import Config
                self.client = boto3.client("s3", config=Config(
                    connect_timeout=10, read_timeout=30, retries={"max_attempts": 3}))

    def put(self, name: str, blob: bytes):
        if self.uri:
            checksum = base64.b64encode(hashlib.sha256(blob).digest()).decode()
            self.client.put_object(Bucket=self.bucket, Key=f"{self.prefix}/{name}",
                                   Body=blob, ChecksumSHA256=checksum)

    def save_config(self):
        self.put("run_config.json", (self.run_dir / "run_config.json").read_bytes())

    def save_batch(self, rows: list[dict], cost: dict):
        # Deterministic identity plus digest prevents replacing a different batch.
        blob = json.dumps({"rows": rows, "cost": cost}, sort_keys=True).encode()
        digest = hashlib.sha256(blob).hexdigest()
        pid = rows[0]["pid"]
        self.put(f"batches/{pid}-{digest}.json", blob)
        # This local acknowledgment is written only after S3 accepted the data.
        if self.uri:
            with (self.run_dir / "s3_commits.jsonl").open("a") as f:
                f.write(json.dumps({"pid": pid, "count": len(rows), "sha256": digest}) + "\n")
                f.flush()
                os.fsync(f.fileno())

    def save_final(self, progress: dict):
        for name in ("raw.jsonl", "cost.jsonl", "cost.json", "run_config.json", "s3_commits.jsonl"):
            path = self.run_dir / name
            if path.exists():
                self.put(name, path.read_bytes())
        # Marker is last: it certifies that the preceding files were uploaded.
        self.put("progress.json", json.dumps(progress, sort_keys=True).encode())


def should_stop(deadline: float | None, now: float, reserve_seconds: float = 300) -> bool:
    return deadline is not None and now >= deadline - reserve_seconds

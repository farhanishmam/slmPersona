"""Package the current LoRA source for Colab without data, credentials or results.

Run from any directory: python scripts/package_lora_colab.py --out /tmp/lora-source.zip
The allowlist includes uncommitted pipeline changes; hashes identify those exact bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sources(root: Path) -> list[Path]:
    files = [root / name for name in (
        "README.md", "CLAUDE.md", "config.yaml", "requirements-lora.txt", "docs/LORA.md",
        "scripts/package_lora_colab.py", "notebooks/colab/twin2k_lora_shared_personal.ipynb",
    )]
    for directory, pattern in (("src", "*.py"), ("tests", "*.py"), ("prompts", "*.txt")):
        files.extend((root / directory).rglob(pattern))
    for p in files:
        if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Missing, symlinked or outside-root source: {p}")
    return sorted(set(files))


def package(out: Path, root: Path = ROOT) -> dict:
    if out.exists():
        raise FileExistsError(f"Refusing to replace {out}; choose a new archive name")
    payload = {str(p.relative_to(root)): p.read_bytes() for p in sources(root)}
    hashes = {p: hashlib.sha256(data).hexdigest() for p, data in payload.items()}
    source_id = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
    manifest = {"schema_version": 1, "source_id": source_id,
                "base_commit": result.stdout.strip() if result.returncode == 0 else None,
                "note": "Snapshot of current source, including uncommitted changes; hashes are authoritative.",
                "files": hashes}
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in payload.items():
            archive.writestr(name, data)
        archive.writestr("SOURCE_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = package(args.out)
    print(json.dumps({"archive": str(args.out.resolve()), "source_id": result["source_id"],
                      "files": len(result["files"])}, indent=2))


if __name__ == "__main__":
    main()

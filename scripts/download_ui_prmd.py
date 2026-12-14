"""Download and checksum-verify the complete archival UI-PRMD release."""

from __future__ import annotations

import hashlib
import json
import subprocess
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


RECORD = "https://zenodo.org/api/records/23104965"
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data_raw" / "UI-PRMD"


def digest(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        raise RuntimeError("curl is required for resumable UI-PRMD downloads")
    response = requests.get(RECORD, timeout=60)
    response.raise_for_status()
    record = response.json()
    def transfer(entry: dict) -> dict:
        name = entry["key"]
        target = DEST / name
        expected_size = entry["size"]
        algorithm, expected_hash = entry["checksum"].split(":", 1)
        if target.exists() and target.stat().st_size == expected_size and digest(target, algorithm) == expected_hash:
            print(f"Verified existing: {name}", flush=True)
        else:
            temp = target.with_name(target.name + ".part")
            url = entry["links"]["self"]
            subprocess.run([curl, "-L", "--fail", "--retry", "5", "--retry-delay", "10",
                            "--connect-timeout", "60", "--silent", "--show-error", "-C", "-",
                            "--output", str(temp), url], check=True)
            if temp.stat().st_size != expected_size or digest(temp, algorithm) != expected_hash:
                raise RuntimeError(f"Checksum or size mismatch for {name}")
            temp.replace(target)
            print(f"Downloaded and verified: {name} ({expected_size:,} bytes)", flush=True)
        return {"file": name, "bytes": expected_size, "source_checksum": entry["checksum"],
                "sha256": digest(target, "sha256"), "source_url": entry["links"]["self"]}

    with ThreadPoolExecutor(max_workers=6) as pool:
        manifest = list(pool.map(transfer, record["files"]))
    (DEST / "download_manifest.json").write_text(json.dumps({"record": RECORD, "doi": record["doi"],
                                                               "files": manifest}, indent=2) + "\n", encoding="utf-8")
    print(f"Complete: {len(manifest)} files in {DEST}", flush=True)


if __name__ == "__main__":
    main()

"""Offline checksum validation of the two public dataset downloads."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path, algorithm: str) -> str:
    value = hashlib.new(algorithm)
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def umons() -> int:
    root = ROOT / "data_raw/UMONS-TAICHI"
    manifest = json.loads((root / "download_verification.json").read_text())
    assert set(manifest) == {"Labels.zip", "Segmented_Kinect.zip", "Segmented_C3D.zip"}
    for filename, entry in manifest.items():
        path = root / filename
        assert path.stat().st_size == entry["size"], filename
        assert digest(path, "md5") == entry["md5"], filename
        print(f"UMONS verified: {filename}", flush=True)
    return len(manifest)


def ui_prmd() -> int:
    root = ROOT / "data_raw/UI-PRMD"
    manifest = json.loads((root / "download_manifest.json").read_text())
    assert len(manifest["files"]) == 7
    for entry in manifest["files"]:
        path = root / entry["file"]
        assert path.stat().st_size == entry["bytes"], entry["file"]
        algorithm, expected = entry["source_checksum"].split(":", 1)
        assert digest(path, algorithm) == expected, entry["file"]
        assert digest(path, "sha256") == entry["sha256"], entry["file"]
        print(f"UI-PRMD verified: {entry['file']}", flush=True)
    return len(manifest["files"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["umons", "ui-prmd", "both"], default="both")
    args = parser.parse_args()
    count = 0
    if args.dataset in ("umons", "both"):
        count += umons()
    if args.dataset in ("ui-prmd", "both"):
        count += ui_prmd()
    print(f"Verified {count} archived files")


if __name__ == "__main__":
    main()

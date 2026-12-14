"""Download the three required archives from the official Zenodo record.

Uses the record API for URLs, sizes and MD5 checksums. Partial files resume.
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import requests

RECORD = "https://zenodo.org/api/records/2784581"
NAMES = {"Labels.zip", "Segmented_Kinect.zip", "Segmented_C3D.zip"}
DEST = Path("data_raw/UMONS-TAICHI")


def resume_mode(start, status, content_range):
    """Return file mode only when the server's response is safe to write."""
    if start:
        if status == 200:
            return "wb"
        if status == 206 and content_range.startswith(f"bytes {start}-"):
            return "ab"
        raise RuntimeError(f"invalid resume response: HTTP {status}, Content-Range={content_range!r}")
    if status != 200:
        raise RuntimeError(f"unexpected initial response: HTTP {status}")
    return "wb"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    response = requests.get(RECORD, timeout=30)
    response.raise_for_status()
    record = response.json()
    metadata = {}
    for item in sorted(record["files"], key=lambda x: x["size"]):
        name = item.get("key", item.get("filename"))
        if name not in NAMES:
            continue
        url = f"https://zenodo.org/records/2784581/files/{name}?download=1"
        expected = item.get("checksum", "").split(":")[-1]
        size = item["size"]
        target = DEST / name
        partial = DEST / (name + ".part")
        if target.exists() and md5(target) == expected:
            metadata[name] = {"size": size, "md5": expected, "source": url,
                              "verified_at_utc": datetime.now(timezone.utc).isoformat(),
                              "zenodo_record": RECORD}
            print(f"verified {name}", flush=True)
            continue
        start = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={start}-"} if start else {}
        print(f"downloading {name} from byte {start}", flush=True)
        with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as stream:
            stream.raise_for_status()
            mode = resume_mode(start, stream.status_code, stream.headers.get("Content-Range", ""))
            with partial.open(mode) as output:
                for chunk in stream.iter_content(1024 * 1024):
                    if chunk:
                        output.write(chunk)
        if partial.stat().st_size != size:
            raise RuntimeError(f"incomplete {name}: {partial.stat().st_size}/{size}")
        actual = md5(partial)
        if actual != expected:
            raise RuntimeError(f"checksum mismatch {name}: {actual} != {expected}")
        partial.replace(target)
        metadata[name] = {"size": size, "md5": actual, "source": url,
                          "verified_at_utc": datetime.now(timezone.utc).isoformat(),
                          "zenodo_record": RECORD}
        print(f"verified {name}: {size} bytes", flush=True)
    (DEST / "download_verification.json").write_text(json.dumps(metadata, indent=2))


def md5(path):
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()

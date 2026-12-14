"""Resume official segmented C3D archive with checked parallel HTTP ranges."""
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests

URL = "https://zenodo.org/records/2784581/files/Segmented_C3D.zip?download=1"
SIZE = 2668864662
MD5 = "6b2746280984014fb18a59f38d0a95d2"
PART = Path("data_raw/UMONS-TAICHI/Segmented_C3D.zip.part")
TARGET = PART.with_suffix("")
CHUNKS = PART.parent / "c3d_range_chunks"
CHUNK_SIZE = 64 * 1024 * 1024


def fetch(start, end):
    path = CHUNKS / f"{start:010d}-{end:010d}.part"
    expected = end - start + 1
    if path.exists() and path.stat().st_size == expected:
        return path
    headers = {"Range": f"bytes={start}-{end}"}
    for attempt in range(5):
        try:
            with requests.get(URL, headers=headers, stream=True, timeout=(30, 120)) as response:
                response.raise_for_status()
                declared = response.headers.get("Content-Range", "")
                if response.status_code != 206 or declared != f"bytes {start}-{end}/{SIZE}":
                    raise RuntimeError(f"bad range response: {response.status_code} {declared!r}")
                with path.open("wb") as output:
                    for block in response.iter_content(1024 * 1024):
                        if block:
                            output.write(block)
            if path.stat().st_size != expected:
                raise RuntimeError(f"short range {start}-{end}: {path.stat().st_size}")
            print(f"range {start}-{end} complete", flush=True)
            return path
        except Exception as exc:
            path.unlink(missing_ok=True)
            if attempt == 4:
                raise
            print(f"range {start}-{end} retry {attempt + 1}: {exc}", flush=True)
            time.sleep(2 ** attempt)


def main():
    if TARGET.exists():
        print("final archive already present", flush=True)
        return
    PART.parent.mkdir(parents=True, exist_ok=True)
    CHUNKS.mkdir(exist_ok=True)
    prefix = PART.stat().st_size if PART.exists() else 0
    if prefix > SIZE:
        raise RuntimeError("partial archive longer than official size")
    ranges = [(start, min(start + CHUNK_SIZE - 1, SIZE - 1))
              for start in range(prefix, SIZE, CHUNK_SIZE)]
    print(f"preserving {prefix} existing bytes; fetching {len(ranges)} ranges", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(fetch, start, end): (start, end) for start, end in ranges}
        for future in as_completed(futures):
            future.result()
    with PART.open("ab") as output:
        for start, end in ranges:
            path = CHUNKS / f"{start:010d}-{end:010d}.part"
            with path.open("rb") as source:
                for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                    output.write(block)
    if PART.stat().st_size != SIZE:
        raise RuntimeError(f"assembled size mismatch: {PART.stat().st_size}")
    with PART.open("rb") as stream:
        digest = hashlib.file_digest(stream, "md5").hexdigest()
    if digest != MD5:
        raise RuntimeError(f"assembled MD5 mismatch: {digest}")
    PART.replace(TARGET)
    for path in CHUNKS.iterdir():
        path.unlink()
    CHUNKS.rmdir()
    print(f"verified {TARGET}: {SIZE} bytes, MD5 {digest}", flush=True)


if __name__ == "__main__":
    main()

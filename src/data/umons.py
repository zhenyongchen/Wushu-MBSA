"""Published UMONS metadata and segmented Kinect parser."""
import csv
import io
import re
import zipfile
from pathlib import Path
import numpy as np

KEY = re.compile(r"(P\d{2}).*?(?:ex|EX)(\d{1,2})([lr]?)", re.I)


def ratings_from_metadata(path):
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    rows = list(csv.reader(lines, delimiter="\t"))
    ratings = {}
    for row in rows:
        if row and re.fullmatch(r"P\d{2}", row[0]):
            ratings[row[0]] = float(row[-1])
    if len(ratings) != 12 or any(not 0 <= value <= 10 for value in ratings.values()):
        raise ValueError("Expected 12 published ratings in [0,10]")
    return ratings


def parse_kinect(data):
    """Each valid row: milliseconds followed by 25 x 3 coordinates."""
    matrix = np.loadtxt(io.BytesIO(data), dtype=np.float64, ndmin=2)
    if matrix.shape[1] != 76 or matrix.shape[0] == 0:
        raise ValueError(f"Kinect shape {matrix.shape}, expected [T,76]")
    times = matrix[:, 0] / 1000
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid Kinect timebase")
    # Repository writer emits millimetres, despite the raw Kinect SDK using metres.
    coords = (matrix[:, 1:].reshape(-1, 25, 3) / 1000).astype(np.float32)
    valid = np.isfinite(coords).all(-1)
    coords[~valid] = 0
    return {"coords": coords, "frame_timestamps": times,
            "joint_valid": valid, "sensor_id": "kinect", "units": "m"}


def iter_kinect(archive):
    with zipfile.ZipFile(archive) as zf:
        for name in sorted(zf.namelist()):
            if name.lower().endswith(".txt"):
                yield name, parse_kinect(zf.read(name))

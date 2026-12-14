"""Read native Qualisys C3D point data with explicit metadata and masks.

The official segmented files contain a ROTATION group that ezc3d 1.7.2
rejects. The c3d package 0.6.0 reads them, so this module uses that parser.
"""
import io
import warnings
import numpy as np
import c3d


def read_c3d_fileobj(fileobj):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="No analog data found")
        reader = c3d.Reader(fileobj)
    labels = [str(x).strip() for x in reader.point_labels]
    units = reader.get_string("POINT.UNITS").strip("\x00 ").lower()
    rate = float(reader.point_rate)
    if units not in ("mm", "m") or rate <= 0 or len(labels) != reader.point_used:
        raise ValueError(f"Invalid C3D units/rate/labels: {units!r}, {rate}, {len(labels)}")
    frames = []
    points = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="No analog data found")
        for frame_no, frame_points, _ in reader.read_frames():
            frames.append(frame_no)
            points.append(frame_points)
    if not points:
        raise ValueError("Empty C3D sequence")
    raw = np.stack(points)
    xyz = raw[..., :3].astype(np.float64)
    residual = raw[..., 3]
    camera = raw[..., 4]
    valid = np.isfinite(xyz).all(-1) & np.isfinite(residual) & (residual >= 0)
    # A zero residual or camera byte may denote modeled/interpolated data; it
    # is not a direct-observation certificate.
    directly_observed = valid & (camera > 0)
    if units == "mm":
        xyz /= 1000
    xyz[~valid] = 0
    frame_numbers = np.asarray(frames)
    if np.any(np.diff(frame_numbers) != 1):
        raise ValueError("Nonconsecutive C3D frame numbers")
    times = frame_numbers / rate
    return {"coords": xyz.astype(np.float32), "frame_timestamps": times,
            "joint_valid": valid, "point_residual": residual,
            "camera_mask": camera, "directly_observed": directly_observed,
            "joint_names": labels, "sensor_id": "qualisys", "units": "m",
            "native_units": units, "fps": rate,
            "first_frame": int(frame_numbers[0]), "last_frame": int(frame_numbers[-1])}


def read_c3d(path):
    with open(path, "rb") as stream:
        return read_c3d_fileobj(stream)


def read_c3d_zip_member(zf, name):
    return read_c3d_fileobj(io.BytesIO(zf.read(name)))

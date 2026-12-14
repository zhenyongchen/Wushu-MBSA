"""Paper-based 18-angle Kinect reconstruction.

Joint quadruples and output order follow the released Encoder＆Align.py.
The released denominator is sqrt(||v1||²+||v2||²), which is not a cosine
normalization and can return values outside [-1, 1]. This reconstruction uses
the mathematically valid product of norms and the audited UMONS Z-up axis.
"""
import numpy as np

JOINT_VECTORS = (
    (6, 5, 5, 4), (10, 9, 9, 8), (5, 4, 4, 20), (9, 8, 8, 20),
    (12, 13, 13, 14), (16, 17, 17, 18), (0, 12, 12, 13),
    (0, 16, 16, 17), (4, 8, 12, 16), (2, 3, 12, 16),
)
VERTICAL_VECTORS = (
    (4, 5), (8, 9), (5, 6), (9, 10),
    (12, 13), (16, 17), (13, 14), (17, 18),
)
FEATURE_NAMES = (
    "left_elbow", "right_elbow", "left_shoulder", "right_shoulder",
    "left_knee", "right_knee", "left_hip", "right_hip",
    "shoulder_hip_torsion", "head_hip_torsion",
    "left_upper_arm_vertical", "right_upper_arm_vertical",
    "left_forearm_vertical", "right_forearm_vertical",
    "left_thigh_vertical", "right_thigh_vertical",
    "left_calf_vertical", "right_calf_vertical",
)


def _angle(a, b):
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    cos = np.divide(np.sum(a * b, axis=-1), den,
                    out=np.full(den.shape, np.nan), where=den > 1e-10)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def extract_angles(coords, valid=None):
    """Return [T,18] degrees; invalid angles remain NaN for fold-fit imputation."""
    x = np.asarray(coords, dtype=float)
    if x.ndim != 3 or x.shape[1:] != (25, 3):
        raise ValueError("Expected Kinect coordinates [T,25,3]")
    mask = np.isfinite(x).all(-1) if valid is None else np.asarray(valid, bool) & np.isfinite(x).all(-1)
    if mask.shape != x.shape[:2]:
        raise ValueError("Validity mask must have shape [T,25]")
    out = np.empty((len(x), 18), dtype=float)
    for j, (a, b, c, d) in enumerate(JOINT_VECTORS):
        out[:, j] = _angle(x[:, b] - x[:, a], x[:, c] - x[:, d])
        out[~(mask[:, a] & mask[:, b] & mask[:, c] & mask[:, d]), j] = np.nan
    vertical = np.array([0., 0., 1.])
    for j, (a, b) in enumerate(VERTICAL_VECTORS, start=10):
        out[:, j] = _angle(x[:, a] - x[:, b], vertical)
        out[~(mask[:, a] & mask[:, b]), j] = np.nan
    return out

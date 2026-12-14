"""Label-independent timing utilities for audited sensor correspondences."""
from fractions import Fraction
import numpy as np
from scipy.signal import resample_poly


def physical_velocity(coords, timestamps, valid):
    coords = np.asarray(coords, dtype=float)
    timestamps = np.asarray(timestamps, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    if coords.ndim != 3 or valid.shape != coords.shape[:2] or len(timestamps) != len(coords):
        raise ValueError("Inconsistent pose and mask shapes")
    dt = np.diff(timestamps)
    if len(dt) == 0 or not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError("Timestamps must increase strictly")
    velocity = np.diff(coords, axis=0) / dt[:, None, None]
    pair_valid = valid[1:] & valid[:-1]
    velocity[~pair_valid] = 0
    return velocity, pair_valid


def resample_pose(coords, timestamps, valid, target_rate):
    """Antialias uniformly sampled native motion before lower-rate sampling."""
    coords = np.asarray(coords, dtype=float)
    timestamps = np.asarray(timestamps, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    if target_rate <= 0 or coords.shape[:2] != valid.shape or len(coords) != len(timestamps):
        raise ValueError("Invalid resampling input")
    dt = np.diff(timestamps)
    if len(dt) == 0 or np.any(dt <= 0):
        raise ValueError("Invalid timebase")
    native_rate = 1 / np.median(dt)
    if np.max(np.abs(dt - np.median(dt))) > .05 * np.median(dt):
        raise ValueError("Irregular timebase requires explicit alignment review")
    ratio = Fraction(target_rate / native_rate).limit_denominator(1000)
    weight = valid.astype(float)
    filtered_weight = resample_poly(weight, ratio.numerator, ratio.denominator,
                                    axis=0, padtype="line")
    filtered_coords = resample_poly(coords * weight[..., None],
                                    ratio.numerator, ratio.denominator, axis=0,
                                    padtype="line")
    output_valid = filtered_weight > .8
    output = filtered_coords / np.maximum(filtered_weight[..., None], 1e-6)
    output[~output_valid] = 0
    new_times = timestamps[0] + np.arange(len(output)) / target_rate
    within = new_times <= timestamps[-1] + 1e-9
    return output[within].astype(np.float32), new_times[within], output_valid[within]

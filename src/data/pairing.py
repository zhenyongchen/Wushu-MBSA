"""Motion-synchrony diagnostics for canonical-name candidate pairs."""
import numpy as np
from scipy.ndimage import gaussian_filter1d


def motion_energy(pose):
    """Median valid 3D point speed, independent of coordinate orientation."""
    x = pose["coords"].astype(float)
    t = pose["frame_timestamps"].astype(float)
    good = pose["joint_valid"]
    if len(t) < 3 or np.any(np.diff(t) <= 0):
        raise ValueError("Insufficient or invalid timestamps")
    velocity = np.linalg.norm(np.diff(x, axis=0), axis=-1) / np.diff(t)[:, None]
    valid = good[1:] & good[:-1]
    velocity[~valid] = np.nan
    energy = np.nanmedian(velocity, axis=1)
    if not np.isfinite(energy).all():
        raise ValueError("Missing motion energy")
    return (t[1:] + t[:-1]) / 2, energy


def synchrony_diagnostic(kinect, qualisys, max_lag_s=.5, grid_rate=30):
    """Find best speed-envelope lag; this is evidence, not pairing proof."""
    tk, ek = motion_energy(kinect)
    tq, eq = motion_energy(qualisys)
    tk = tk - tk[0]
    tq = tq - tq[0]
    duration_k = float(tk[-1] - tk[0])
    duration_q = float(tq[-1] - tq[0])
    common_end = min(duration_k, duration_q)
    if common_end < 1:
        raise ValueError("Insufficient common duration")
    grid = np.arange(0, common_end, 1 / grid_rate)
    # Gaussian smoothing suppresses sensor-specific high-frequency noise.
    sk = gaussian_filter1d(np.interp(grid, tk, ek), 2)
    sq = gaussian_filter1d(np.interp(grid, tq, eq), 2)
    max_shift = int(round(max_lag_s * grid_rate))
    best = (-np.inf, 0)
    for shift in range(-max_shift, max_shift + 1):
        a = sk[max(shift, 0): len(grid) + min(shift, 0)]
        b = sq[max(-shift, 0): len(grid) + min(-shift, 0)]
        if len(a) < grid_rate:
            continue
        if np.std(a) < 1e-8 or np.std(b) < 1e-8:
            continue
        corr = float(np.corrcoef(a, b)[0, 1])
        if corr > best[0]:
            best = (corr, shift)
    if not np.isfinite(best[0]):
        raise ValueError("Flat or invalid motion envelopes")
    return {"duration_k_s": duration_k, "duration_q_s": duration_q,
            "duration_difference_s": abs(duration_k - duration_q),
            "max_speed_correlation": best[0], "best_lag_s": best[1] / grid_rate,
            "overlap_s": common_end - abs(best[1]) / grid_rate}

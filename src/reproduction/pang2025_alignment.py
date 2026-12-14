"""Uniform sampling and explicit multivariate DTW reconstruction."""
import numpy as np
from numba import njit


def uniform_sample(angles, points=32):
    x = np.asarray(angles, float)
    if x.ndim != 2 or x.shape[1] != 18 or len(x) == 0 or points < 1:
        raise ValueError("Expected nonempty [T,18] angles and positive points")
    # Matches released Encoder＆Align.py index construction, including endpoint=False.
    indices = np.linspace(0, len(x) - 1, points, endpoint=False, dtype=int)
    return x[indices]


def dtw_align(angles, reference):
    """Map every reference position to the mean of its matched input frames.

    Exact multivariate Euclidean DTW, no path window. The public XSQ code uses
    fastdtw then a keyframe refinement with undisclosed applicability to UMONS;
    this is an explicit approximate reconstruction, not an exact reproduction.
    """
    x, ref = np.asarray(angles, float), np.asarray(reference, float)
    if x.ndim != 2 or ref.ndim != 2 or x.shape[1:] != (18,) or ref.shape[1:] != (18,):
        raise ValueError("Expected [T,18] and [R,18]")
    if not len(x) or not len(ref):
        raise ValueError("Empty sequence")
    # NaN handling is sequence-local solely for alignment distance; downstream
    # model imputation is fit within the training fold.
    x = np.where(np.isfinite(x), x, 0.)
    ref = np.where(np.isfinite(ref), ref, 0.)
    n, m = len(x), len(ref)
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i, j] = np.linalg.norm(x[i-1] - ref[j-1]) + min(
                cost[i-1, j], cost[i, j-1], cost[i-1, j-1])
    path = []
    i, j = n, m
    while i and j:
        path.append((i-1, j-1))
        step = np.argmin((cost[i-1, j-1], cost[i-1, j], cost[i, j-1]))
        if step == 0:
            i -= 1; j -= 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    path.reverse()
    aligned = np.stack([x[[i for i, j in path if j == r]].mean(0) for r in range(m)])
    return aligned, np.asarray(path, dtype=int), float(cost[n, m])


@njit(cache=True)
def _dtw_fast(x, ref):
    n, m = x.shape[0], ref.shape[0]
    cost = np.full((n+1, m+1), np.inf)
    cost[0, 0] = 0.
    for i in range(1, n+1):
        for j in range(1, m+1):
            dist = 0.
            for k in range(18):
                z = x[i-1, k]-ref[j-1, k]
                dist += z*z
            cost[i, j] = np.sqrt(dist) + min(cost[i-1, j-1], cost[i-1, j], cost[i, j-1])
    sums = np.zeros((m, 18))
    counts = np.zeros(m)
    i, j = n, m
    while i and j:
        for k in range(18):
            sums[j-1, k] += x[i-1, k]
        counts[j-1] += 1
        diag, up, left = cost[i-1, j-1], cost[i-1, j], cost[i, j-1]
        if diag <= up and diag <= left:
            i -= 1; j -= 1
        elif up <= left:
            i -= 1
        else:
            j -= 1
    for j in range(m):
        for k in range(18):
            sums[j, k] /= counts[j]
    return sums, cost[n, m]


def dtw_align_fast(angles, reference):
    x, ref = np.asarray(angles, float), np.asarray(reference, float)
    if x.ndim != 2 or ref.ndim != 2 or x.shape[1] != 18 or ref.shape[1] != 18 or not len(x) or not len(ref):
        raise ValueError("Expected nonempty [T,18] and [R,18]")
    return _dtw_fast(np.nan_to_num(x), np.nan_to_num(ref))

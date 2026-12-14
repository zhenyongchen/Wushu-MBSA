"""Construct bounded, mask-aware subject bags from screened paired segments."""
import zipfile
import numpy as np
import torch
from .align import resample_pose
from .c3d import read_c3d_zip_member
from .umons import parse_kinect


def _on_grid(pose, relative_times, grid):
    rate = (len(grid) - 1) / (grid[-1] - grid[0])
    dt = np.diff(relative_times)
    native_rate = 1 / np.median(dt)
    if np.max(np.abs(dt - np.median(dt))) > .05 * np.median(dt):
        # Explicitly regularize small Kinect timing gaps. Interpolated frames
        # remain invalid when the source gap exceeds 1.5 native frame periods.
        regular_times = np.arange(relative_times[0], relative_times[-1] + 1e-9,
                                  1 / native_rate)
        native_coords = np.zeros((len(regular_times), pose["coords"].shape[1], 3), np.float32)
        native_valid = np.zeros((len(regular_times), pose["coords"].shape[1]), bool)
        right = np.searchsorted(relative_times, regular_times, side="left")
        left = np.clip(right - 1, 0, len(relative_times) - 1)
        right = np.clip(right, 0, len(relative_times) - 1)
        local_gap = relative_times[right] - relative_times[left]
        for joint in range(pose["coords"].shape[1]):
            for axis in range(3):
                native_coords[:, joint, axis] = np.interp(
                    regular_times, relative_times, pose["coords"][:, joint, axis])
            native_valid[:, joint] = (pose["joint_valid"][left, joint] &
                                      pose["joint_valid"][right, joint] &
                                      (local_gap <= 1.5 / native_rate))
        pose = {**pose, "coords": native_coords, "joint_valid": native_valid}
        relative_times = regular_times
    if rate < native_rate * .95:
        coords, times, valid = resample_pose(pose["coords"], relative_times,
                                             pose["joint_valid"], rate)
    else:
        coords, times, valid = pose["coords"], relative_times, pose["joint_valid"]
    effective_rate = 1 / np.median(np.diff(times))
    output = np.zeros((len(grid), coords.shape[1], 3), np.float32)
    output_valid = np.zeros((len(grid), coords.shape[1]), bool)
    for joint in range(coords.shape[1]):
        good = np.flatnonzero(valid[:, joint])
        if len(good) < 2:
            continue
        for axis in range(3):
            output[:, joint, axis] = np.interp(grid, times[good], coords[good, joint, axis])
        right = np.searchsorted(times[good], grid, side="left")
        inside = (right > 0) & (right < len(good))
        left_index = np.clip(right - 1, 0, len(good) - 1)
        right_index = np.clip(right, 0, len(good) - 1)
        gap = times[good[right_index]] - times[good[left_index]]
        output_valid[:, joint] = inside & (gap <= 2.5 / effective_rate)
    output[~output_valid] = 0
    return output, output_valid


def align_candidate(kinect, qualisys, lag_s, frames=64):
    tk = kinect["frame_timestamps"] - kinect["frame_timestamps"][0]
    tq = qualisys["frame_timestamps"] - qualisys["frame_timestamps"][0] + lag_s
    start, end = max(tk[0], tq[0]), min(tk[-1], tq[-1])
    if end - start < 1:
        raise ValueError("Insufficient paired overlap")
    grid = np.linspace(start, end, frames)
    k, kv = _on_grid(kinect, tk, grid)
    q, qv = _on_grid(qualisys, tq, grid)
    return k, q, kv, qv, grid


def one_subject_bag(rows, kinect_archive, c3d_archive, rating, frames=64):
    """One deterministic highest-correlation repetition per gesture.

    This is an integration smoke path, not the final evaluation sampling policy.
    """
    subject_ids = rows.participant_id.unique()
    if len(subject_ids) != 1:
        raise ValueError("Bag must contain one practitioner")
    k = np.zeros((1, 13, 1, frames, 25, 3), np.float32)
    q = np.zeros((1, 13, 1, frames, 68, 3), np.float32)
    kv = np.zeros((1, 13, 1, frames, 25), bool)
    qv = np.zeros((1, 13, 1, frames, 68), bool)
    reps = np.zeros((1, 13, 1), bool)
    with zipfile.ZipFile(kinect_archive) as kz, zipfile.ZipFile(c3d_archive) as qz:
        for gesture in range(1, 14):
            subset = rows.loc[rows.gesture_id == gesture].sort_values("max_speed_correlation", ascending=False)
            if subset.empty:
                continue
            row = subset.iloc[0]
            kp = parse_kinect(kz.read(row.kinect_path))
            qp = read_c3d_zip_member(qz, row.qualisys_path)
            ka, qa, km, qm, _ = align_candidate(kp, qp, row.best_lag_s, frames)
            k[0, gesture - 1, 0] = ka
            q[0, gesture - 1, 0] = qa
            kv[0, gesture - 1, 0] = km
            qv[0, gesture - 1, 0] = qm
            reps[0, gesture - 1, 0] = km.any() and qm.any()
    return {"kinect": torch.from_numpy(k), "qualisys": torch.from_numpy(q),
            "joint_valid_k": torch.from_numpy(kv), "joint_valid_q": torch.from_numpy(qv),
            "valid_repetitions": torch.from_numpy(reps),
            "gesture_ids": torch.arange(13),
            "rating": torch.tensor([rating], dtype=torch.float32),
            "participant_id": subject_ids[0]}

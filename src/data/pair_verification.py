"""Label-event and independent-motion checks for UMONS candidate pairs."""
from collections import Counter
from pathlib import Path
import re
import zipfile
import numpy as np
import pandas as pd
import yaml
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly

from src.data.anatomy import anchors
from src.data.c3d import read_c3d_zip_member
from src.data.umons import parse_kinect

OUT = Path("reports/multimodal")
GESTURES = ["ex1", "ex2", "ex3", "ex4", "ex5l", "ex5r",
            "tech1l", "tech1r", "tech2l", "tech2r", "tech3l", "tech3r",
            "tech4l", "tech4r", "tech5l", "tech5r", "tech6l", "tech6r",
            "tech7l", "tech7r", "tech8l", "tech8r"]
CODES = ["G01D01", "G02D01", "G03D01", "G04D01", "G05D01", "G05D02",
         "G06D01", "G06D02", "G07D01", "G07D02", "G08D01", "G08D02",
         "G09D01", "G09D02", "G10D01", "G10D02", "G11D01", "G11D02",
         "G12D01", "G12D02", "G13D01", "G13D02"]
LABEL_TO_CODE = dict(zip(GESTURES, CODES))


def label_ids(data, parent):
    counts = Counter()
    ids = set()
    for line in data.decode("utf-8-sig", errors="replace").splitlines():
        parts = line.strip().split()
        if len(parts) < 2 or parts[1] == "_":
            continue
        label = parts[1].lower()
        if label not in LABEL_TO_CODE:
            raise ValueError(f"Unknown label {label} in {parent}")
        code = LABEL_TO_CODE[label]
        counts[code] += 1
        ids.add(f"{parent}{code}S{counts[code]:02d}")
    return ids


def speed_signal(pose, name, q_downsample=False):
    position, valid = anchors(pose)[name]
    t = pose["frame_timestamps"]
    speed = np.linalg.norm(np.diff(position, axis=0), axis=1) / np.diff(t)
    good = valid[1:] & valid[:-1]
    if not good.any():
        return None, None
    speed[~good] = np.nan
    finite = np.isfinite(speed)
    speed = np.interp(np.arange(len(speed)), np.flatnonzero(finite), speed[finite])
    mid = (t[1:] + t[:-1]) / 2
    mid -= mid[0]
    if q_downsample:
        speed = resample_poly(speed, 30, 179, padtype="line")
        mid = np.arange(len(speed)) / 30
    return mid, speed


def shifted_correlation(k, q, name, lag_s, duration):
    tk, sk = speed_signal(k, name)
    tq, sq = speed_signal(q, name, q_downsample=True)
    if tk is None or tq is None or duration < 2:
        return np.nan
    grid = np.arange(0, min(duration, tk[-1], tq[-1]), 1 / 30)
    if len(grid) < 60:
        return np.nan
    a = gaussian_filter1d(np.interp(grid, tk, sk), 2)
    b = gaussian_filter1d(np.interp(grid, tq, sq), 2)
    shift = int(round(lag_s * 30))
    a = a[max(shift, 0): len(grid) + min(shift, 0)]
    b = b[max(-shift, 0): len(grid) + min(-shift, 0)]
    if len(a) < 60 or min(np.std(a), np.std(b)) < 1e-8:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path("configs/multimodal.yaml").read_text())
    audit = pd.read_csv("reports/sensor_alignment_audit.csv")
    quality = pd.read_csv(OUT / "c3d_recording_manifest.csv").set_index("sample_id")
    label_cache = {}
    rows = []
    with zipfile.ZipFile(cfg["source_label_archive"]) as labels, \
         zipfile.ZipFile(cfg["kinect_archive"]) as kz, \
         zipfile.ZipFile(cfg["qualisys_archive"]) as qz:
        label_names = set(labels.namelist())
        for ix, row in enumerate(audit.itertuples(index=False)):
            record = row._asdict()
            sample = row.sample_id
            parent = sample[:9]
            label_path = f"Labels/{parent}.lab"
            if parent not in label_cache:
                label_cache[parent] = label_ids(labels.read(label_path), parent) if label_path in label_names else set()
            record["shared_label_event_verified"] = sample in label_cache[parent]
            record["source_recording_id"] = parent
            record["pelvis_speed_correlation_at_selected_lag"] = np.nan
            record["wrist_speed_correlation_at_selected_lag"] = np.nan
            record["marker_postprocessed_valid_fraction"] = (
                quality.loc[sample, "missing_by_residual_fraction"] if sample in quality.index else np.nan)
            record["marker_postprocessed_valid_fraction"] = (
                1 - record["marker_postprocessed_valid_fraction"] if np.isfinite(
                    record["marker_postprocessed_valid_fraction"]) else np.nan)
            if pd.notna(row.max_speed_correlation) and record["shared_label_event_verified"]:
                try:
                    k = parse_kinect(kz.read(row.kinect_path))
                    q = read_c3d_zip_member(qz, row.qualisys_path)
                    duration = min(row.duration_k_s, row.duration_q_s)
                    record["pelvis_speed_correlation_at_selected_lag"] = shifted_correlation(
                        k, q, "pelvis", row.best_lag_s, duration)
                    wrist = [shifted_correlation(k, q, side, row.best_lag_s, duration)
                             for side in ("wrist_l", "wrist_r")]
                    finite_wrist = [value for value in wrist if np.isfinite(value)]
                    record["wrist_speed_correlation_at_selected_lag"] = (
                        float(np.mean(finite_wrist)) if finite_wrist else np.nan)
                except Exception as exc:
                    record["independent_signal_error"] = repr(exc)
            max_diff = max(cfg["max_duration_difference_s_floor"],
                           cfg["max_duration_difference_fraction"] *
                           min(row.duration_k_s, row.duration_q_s)) if pd.notna(row.duration_k_s) else np.nan
            checks = {
                "label_event": record["shared_label_event_verified"],
                "duration": pd.notna(row.duration_difference_s) and row.duration_difference_s <= max_diff,
                "main_motion": pd.notna(row.max_speed_correlation) and
                               row.max_speed_correlation >= cfg["main_motion_energy_min_correlation"],
                "pelvis_motion": pd.notna(record["pelvis_speed_correlation_at_selected_lag"]) and
                                 record["pelvis_speed_correlation_at_selected_lag"] >=
                                 cfg["pelvis_speed_min_correlation"],
                "wrist_motion": pd.notna(record["wrist_speed_correlation_at_selected_lag"]) and
                                record["wrist_speed_correlation_at_selected_lag"] >=
                                cfg["wrist_speed_min_correlation"],
                "lag": pd.notna(row.best_lag_s) and abs(row.best_lag_s) <=
                       cfg["max_start_lag_kinect_frames"] / cfg["kinect_nominal_rate_hz"],
                "overlap": pd.notna(row.overlap_s) and row.overlap_s >= cfg["min_overlap_s"],
                "postprocessed_marker_valid": pd.notna(record["marker_postprocessed_valid_fraction"]) and
                                              record["marker_postprocessed_valid_fraction"] >=
                                              cfg["minimum_postprocessed_marker_valid_fraction"]}
            record["failed_checks"] = ";".join(name for name, passed in checks.items() if not passed)
            record["algorithmic_pair_status"] = "high_evidence_relative_pair" if all(checks.values()) else "rejected"
            record["absolute_sync_offset_recovered"] = False
            record["original_marker_observation_quality_recovered"] = False
            rows.append(record)
            if (ix + 1) % 250 == 0:
                print(ix + 1, "/", len(audit), flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "paired_recordings_candidates.csv", index=False)
    frame.loc[frame.algorithmic_pair_status == "high_evidence_relative_pair"].to_csv(
        OUT / "verified_paired_recordings.csv", index=False)
    frame.loc[frame.algorithmic_pair_status == "rejected"].to_csv(
        OUT / "rejected_pairs.csv", index=False)
    frame[["sample_id", "shared_label_event_verified", "duration_difference_s",
           "max_speed_correlation", "pelvis_speed_correlation_at_selected_lag",
           "wrist_speed_correlation_at_selected_lag", "best_lag_s", "overlap_s",
           "algorithmic_pair_status", "failed_checks"]].to_csv(
               OUT / "synchronization_diagnostics.csv", index=False)
    sensitivity = []
    for frames in cfg["lag_sensitivity_kinect_frames"]:
        sensitivity.append({"max_lag_frames": frames,
                            "high_evidence_pairs": int(((frame.algorithmic_pair_status ==
                                "high_evidence_relative_pair") &
                                (frame.best_lag_s.abs() <= frames / 30)).sum())})
    pd.DataFrame(sensitivity).to_csv(OUT / "synchronization_tolerance_sensitivity.csv", index=False)
    print(frame.algorithmic_pair_status.value_counts().to_dict())
    print(pd.DataFrame(sensitivity).to_string(index=False))


if __name__ == "__main__":
    main()

"""Full-archive marker, timebase, and anatomical-axis audit."""
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from .anatomy import anchors, frame_anatomy
from .c3d import read_c3d_zip_member
from .umons import parse_kinect

STEM = re.compile(r"(P\d{2}T\d{2}C\d{2}G\d{2}D\d{2}S\d{2})", re.I)


def cosine(a, b):
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denominator) if denominator > 1e-8 else np.nan


def audit(kinect_zip, c3d_zip, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with zipfile.ZipFile(kinect_zip) as kz, zipfile.ZipFile(c3d_zip) as qz:
        knames = {STEM.search(name).group(1).upper(): name for name in kz.namelist()
                  if name.lower().endswith(".txt") and STEM.search(name)}
        for qname in sorted(qz.namelist()):
            if not qname.lower().endswith(".c3d"):
                continue
            match = STEM.search(qname)
            if not match:
                raise ValueError(f"Unknown C3D name: {qname}")
            sample_id = match.group(1).upper()
            row = {"sample_id": sample_id, "participant_id": sample_id[:3],
                   "kinect_available": sample_id in knames, "qualisys_path": qname}
            try:
                q = read_c3d_zip_member(qz, qname)
                row.update({"q_marker_count": len(q["joint_names"]),
                            "q_layout_sha256": hashlib.sha256(
                                "|".join(q["joint_names"]).encode()).hexdigest(),
                            "q_rate_hz": q["fps"], "q_units": q["native_units"],
                            "q_frames": len(q["coords"]),
                            "q_valid_fraction": float(q["joint_valid"].mean()),
                            "q_direct_observation_fraction": float(q["directly_observed"].mean()),
                            "q_residual_zero_fraction": float((q["point_residual"] == 0).mean())})
                qa = frame_anatomy(anchors(q), len(q["coords"]) // 2)
                row.update({"q_head_pelvis_x": qa["vertical"][0],
                            "q_head_pelvis_y": qa["vertical"][1],
                            "q_head_pelvis_z": qa["vertical"][2],
                            "q_torso_length_m": qa["torso_length"],
                            "q_shoulder_width_m": qa["shoulder_width"]})
                if sample_id in knames:
                    k = parse_kinect(kz.read(knames[sample_id]))
                    ka = frame_anatomy(anchors(k), len(k["coords"]) // 2)
                    dt = np.diff(k["frame_timestamps"])
                    row.update({"k_frames": len(k["coords"]),
                                "k_median_dt_s": float(np.median(dt)),
                                "k_max_dt_s": float(np.max(dt)),
                                "k_gap_frames_over_50ms": int((dt > .05).sum()),
                                "k_valid_fraction": float(k["joint_valid"].mean()),
                                "k_head_pelvis_x": ka["vertical"][0],
                                "k_head_pelvis_y": ka["vertical"][1],
                                "k_head_pelvis_z": ka["vertical"][2],
                                "k_torso_length_m": ka["torso_length"],
                                "k_shoulder_width_m": ka["shoulder_width"],
                                "vertical_axis_cosine": cosine(ka["vertical"], qa["vertical"]),
                                "lateral_axis_cosine": cosine(ka["lateral"], qa["lateral"]),
                                "torso_length_ratio_k_over_q": ka["torso_length"] / qa["torso_length"]})
            except Exception as exc:
                row["audit_error"] = repr(exc)
            records.append(row)
    frame = pd.DataFrame(records)
    frame.to_csv(output, index=False)
    summary = {"c3d_segments": len(frame), "paired_filename_segments": int(frame.kinect_available.sum()),
               "marker_counts": frame.q_marker_count.value_counts(dropna=False).to_dict(),
               "layout_hashes": frame.q_layout_sha256.value_counts(dropna=False).to_dict(),
               "rates_hz": frame.q_rate_hz.value_counts(dropna=False).to_dict(),
               "native_units": frame.q_units.value_counts(dropna=False).to_dict(),
               "audit_errors": int(frame.audit_error.notna().sum()) if "audit_error" in frame else 0,
               "vertical_cosine_median": float(frame.vertical_axis_cosine.median()),
               "lateral_cosine_median": float(frame.lateral_axis_cosine.median()),
               "kinect_gap_frames_over_50ms_total": int(frame.k_gap_frames_over_50ms.sum()),
               "kinect_sequences_with_gap": int((frame.k_gap_frames_over_50ms > 0).sum())}
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    print(audit("data_raw/UMONS-TAICHI/Segmented_Kinect.zip",
                "data_raw/UMONS-TAICHI/Segmented_C3D.zip",
                "reports/umons_anatomy_audit.csv"))


if __name__ == "__main__":
    main()

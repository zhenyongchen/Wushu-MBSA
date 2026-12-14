"""Compute label-blind synchrony diagnostics for every filename candidate."""
import argparse
from pathlib import Path
import zipfile
import pandas as pd
from .c3d import read_c3d_zip_member
from .pairing import synchrony_diagnostic
from .umons import parse_kinect


def audit_pairs(manifest, kinect_archive, c3d_archive, output):
    frame = pd.read_parquet(manifest)
    candidates = frame.loc[frame.pairing_status == "candidate_unverified"].copy()
    results = []
    with zipfile.ZipFile(kinect_archive) as kz, zipfile.ZipFile(c3d_archive) as qz:
        for row in candidates.itertuples(index=False):
            entry = {"sample_id": row.sample_id, "participant_id": row.participant_id,
                     "gesture_id": row.gesture_id, "direction_id": row.direction_id,
                     "kinect_path": row.kinect_path, "qualisys_path": row.qualisys_path}
            try:
                k = parse_kinect(kz.read(row.kinect_path))
                q = read_c3d_zip_member(qz, row.qualisys_path)
                metrics = synchrony_diagnostic(k, q)
                entry.update(metrics)
                entry["n_frames_k"] = len(k["coords"])
                entry["n_frames_q"] = len(q["coords"])
                entry["fps_q"] = q["fps"]
                entry["marker_count"] = len(q["joint_names"])
                entry["valid_fraction_q"] = float(q["joint_valid"].mean())
                entry["direct_observation_fraction_q"] = float(q["directly_observed"].mean())
                # Screening only. Representative plots and metadata checks are
                # still required before any pair is called verified.
                duration_limit = max(.2, .05 * min(metrics["duration_k_s"], metrics["duration_q_s"]))
                entry["screen_status"] = (
                    "timing_consistent_needs_review" if
                    metrics["duration_difference_s"] <= duration_limit and
                    metrics["max_speed_correlation"] >= .5 and
                    abs(metrics["best_lag_s"]) <= .5 and
                    metrics["overlap_s"] >= 2 else "timing_discordant_needs_review")
            except Exception as exc:
                entry["screen_status"] = "parse_or_metric_error"
                entry["error"] = repr(exc)
            results.append(entry)
    result = pd.DataFrame(results)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data_manifests/umons_paired_sequences.parquet")
    parser.add_argument("--kinect", default="data_raw/UMONS-TAICHI/Segmented_Kinect.zip")
    parser.add_argument("--c3d", default="data_raw/UMONS-TAICHI/Segmented_C3D.zip")
    parser.add_argument("--output", default="reports/sensor_alignment_audit.csv")
    args = parser.parse_args()
    result = audit_pairs(args.manifest, args.kinect, args.c3d, args.output)
    print(result.screen_status.value_counts().to_string())


if __name__ == "__main__":
    main()

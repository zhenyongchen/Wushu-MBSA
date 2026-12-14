"""Create immutable per-segment V2 biomechanical feature cache."""
import json
from pathlib import Path
import zipfile
import pandas as pd
from src.data.c3d import read_c3d_zip_member
from src.data.umons import parse_kinect
from .biomechanics import extract_pose_features


def build(audit_path, output):
    audit = pd.read_csv(audit_path)
    rows = []
    with zipfile.ZipFile("data_raw/UMONS-TAICHI/Segmented_Kinect.zip") as kz, \
            zipfile.ZipFile("data_raw/UMONS-TAICHI/Segmented_C3D.zip") as qz:
        for row in audit.itertuples(index=False):
            result = {"sample_id": row.sample_id, "participant_id": row.participant_id,
                      "gesture_id": row.gesture_id, "direction_id": row.direction_id,
                      "screen_status": row.screen_status,
                      "pair_correlation": row.max_speed_correlation,
                      "pair_duration_difference_s": row.duration_difference_s,
                      "pair_lag_s": row.best_lag_s}
            try:
                k = extract_pose_features(parse_kinect(kz.read(row.kinect_path)))
                q = extract_pose_features(read_c3d_zip_member(qz, row.qualisys_path))
                result.update({"k__" + key: value for key, value in k.items()})
                result.update({"q__" + key: value for key, value in q.items()})
            except Exception as exc:
                result["feature_error"] = repr(exc)
            rows.append(result)
    frame = pd.DataFrame(rows)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    summary = {"rows": len(frame), "failed_rows": int(frame.feature_error.notna().sum())
               if "feature_error" in frame else 0,
               "kinect_feature_names": sorted(x for x in frame if x.startswith("k__")),
               "qualisys_feature_names": sorted(x for x in frame if x.startswith("q__")),
               "screen_status_counts": frame.screen_status.value_counts().to_dict()}
    Path("reports/v2_feature_bank_audit.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    report = build("reports/sensor_alignment_audit.csv",
                   "data_processed/umons_feature_bank_v2.parquet")
    print({key: value for key, value in report.items() if not key.endswith("names")})


if __name__ == "__main__":
    main()

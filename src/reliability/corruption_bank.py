"""Fixed synthetic damage feature cache; no expert ratings are read."""
import hashlib
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from src.data.c3d import read_c3d_zip_member
from src.data.umons import parse_kinect
from src.features.biomechanics import extract_pose_features

SEVERITIES = {"mild": (.10, .010), "severe": (.30, .050)}


def damage(pose, sample_id, severity):
    fraction, noise = SEVERITIES[severity]
    seed = int.from_bytes(hashlib.sha256(
        f"{sample_id}:{pose['sensor_id']}:{severity}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    result = {**pose, "coords": pose["coords"].copy(),
              "joint_valid": pose["joint_valid"].copy()}
    missing = rng.random(result["joint_valid"].shape) < fraction
    result["joint_valid"] &= ~missing
    result["coords"] += rng.normal(0, noise, size=result["coords"].shape).astype(np.float32)
    result["coords"][~result["joint_valid"]] = 0
    return result


def build(audit_path, output):
    audit = pd.read_csv(audit_path)
    rows = []
    errors = []
    with zipfile.ZipFile("data_raw/UMONS-TAICHI/Segmented_Kinect.zip") as kz, \
            zipfile.ZipFile("data_raw/UMONS-TAICHI/Segmented_C3D.zip") as qz:
        for row in audit.itertuples(index=False):
            pair = {"kinect": parse_kinect(kz.read(row.kinect_path)),
                    "qualisys": read_c3d_zip_member(qz, row.qualisys_path)}
            for sensor, pose in pair.items():
                for severity in SEVERITIES:
                    record = {"sample_id": row.sample_id, "participant_id": row.participant_id,
                              "sensor": sensor, "severity": severity}
                    try:
                        feature = extract_pose_features(damage(pose, row.sample_id, severity))
                        record.update({"f__" + key: value for key, value in feature.items()})
                    except Exception as exc:
                        record["error"] = repr(exc)
                        errors.append(record)
                    rows.append(record)
    frame = pd.DataFrame(rows)
    output = Path(output)
    output.parent.mkdir(exist_ok=True)
    frame.to_parquet(output, index=False)
    report = {"rows": len(frame), "errors": len(errors), "severities": SEVERITIES,
              "error_examples": errors[:10]}
    Path("reports/v2_corruption_bank_audit.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    print(build("reports/sensor_alignment_audit.csv",
                "data_processed/v2_corruption_bank.parquet"))


if __name__ == "__main__":
    main()

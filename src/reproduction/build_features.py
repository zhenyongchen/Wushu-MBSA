"""Generate original-order [T,18] angles and 32-point complete-cohort cache."""
from pathlib import Path
import json
import zipfile
import numpy as np
import pandas as pd
from src.data.umons import parse_kinect, ratings_from_metadata
from .pang2025_features import extract_angles, FEATURE_NAMES, JOINT_VECTORS, VERTICAL_VECTORS
from .pang2025_alignment import uniform_sample


def main():
    out = Path("reports/reproduction")
    out.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet("data_manifests/umons_complete_cohort.parquet")
    ratings = ratings_from_metadata("external/UMONS-TAICHI/Metadata.txt")
    rows, features, invalid, full_angles = [], [], [], []
    with zipfile.ZipFile("data_raw/UMONS-TAICHI/Segmented_Kinect.zip") as archive:
        for row in manifest.itertuples(index=False):
            pose = parse_kinect(archive.read(row.kinect_path))
            angles = extract_angles(pose["coords"], pose["joint_valid"])
            sampled = uniform_sample(angles)
            features.append(sampled)
            full_angles.append(angles.astype("float32"))
            invalid.append(np.mean(~np.isfinite(angles), axis=0))
            rows.append((row.sample_id, row.participant_id, row.gesture_id,
                         len(angles), ratings[row.participant_id],
                         float(np.isfinite(angles).mean())))
    features = np.stack(features).astype("float32")
    meta = pd.DataFrame(rows, columns=["sample_id", "participant_id", "gesture_id",
                                       "n_frames", "rating", "finite_angle_fraction"])
    meta.to_parquet("data_processed/pang2025_feature_metadata.parquet", index=False)
    np.save("data_processed/pang2025_uniform32_angles.npy", features)
    offsets = np.r_[0, np.cumsum([len(a) for a in full_angles])]
    np.savez_compressed("data_processed/pang2025_full_angles.npz",
                        angles=np.concatenate(full_angles), offsets=offsets)
    audit = pd.DataFrame({"feature_index": range(18), "name": FEATURE_NAMES,
                          "released_definition": [str(v) for v in JOINT_VECTORS + VERTICAL_VECTORS],
                          "invalid_frame_fraction": np.mean(invalid, axis=0)})
    audit.to_csv(out / "angle_definition_audit.csv", index=False)
    summary = {"sequences": len(features), "shape": list(features.shape),
               "all_finite_sequence_fraction": float(np.isfinite(features).all((1, 2)).mean()),
               "coordinate_axis": "UMONS segmented Z-up; source XSQ code hardcodes Y-up",
               "mathematical_deviation": "corrected cosine denominator to product of norms"}
    (out / "feature_validation.md").write_text(
        "# Pang 18-angle feature validation\n\n"
        + json.dumps(summary, indent=2) + "\n\n"
        "Unit tests cover known 0 and 180 degree poses, invalid coordinates and array shapes. "
        "The official source vector indices and ordering are retained. Its cosine denominator "
        "uses the square root of summed squared norms instead of their product; this is "
        "mathematically invalid and can create arccos NaNs. The reconstruction corrects it "
        "and marks this as an approximate, not bit-exact, reproduction. UMONS segmented "
        "coordinates use Z-up, unlike the XSQ code's Y-up reference. Angles with zero "
        "length or missing joints are NaN; model imputation must be training-fold fitted.\n",
        encoding="utf8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

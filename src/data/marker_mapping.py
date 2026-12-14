"""Document actual marker/joint anchors used by the existing V2 feature bank."""
from pathlib import Path
import pandas as pd

from src.data.anatomy import KINECT_ANCHORS, QUALISYS_ANCHORS, KINECT_JOINTS

OUT = Path("reports/multimodal")


def family(name):
    if "_angle_deg_" in name:
        return "joint_angle"
    if "speed" in name or "path_length" in name:
        return "movement_speed_or_path"
    if "asymmetry" in name:
        return "symmetry"
    if "duration" in name or "frame_interval" in name:
        return "temporal"
    if "valid_fraction" in name or "gap_fraction" in name:
        return "recording_quality"
    if "length" in name or "width" in name or "reach" in name:
        return "body_dimension_or_reach"
    return "other"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bank = pd.read_parquet("data_processed/umons_feature_bank_v2.parquet")
    k = sorted(c[3:] for c in bank if c.startswith("k__") and c != "k__frame_count")
    q = sorted(c[3:] for c in bank if c.startswith("q__") and c != "q__frame_count")
    if len(k) != 60 or len(q) != 60 or k != q:
        raise ValueError("V2 feature-bank sensor columns changed")
    mapping = []
    for anchor in sorted(KINECT_ANCHORS):
        mapping.append({"anatomical_anchor": anchor,
                        "kinect_joint_names": ";".join(KINECT_JOINTS[i] for i in KINECT_ANCHORS[anchor]),
                        "qualisys_marker_names": ";".join(QUALISYS_ANCHORS[anchor]),
                        "correspondence": "approximate_skin_marker_to_joint_center",
                        "calibrated_joint_center": False})
    pd.DataFrame(mapping).to_csv(OUT / "anatomical_anchor_mapping.csv", index=False)
    rows = []
    for name in k:
        fam = family(name)
        rows.append({"feature_name": name, "family": fam,
                     "kinect_column": "k__" + name, "qualisys_column": "q__" + name,
                     "computed_in_both": True,
                     "anatomically_identical": False,
                     "interpretation": "same summary formula; approximate different anatomical locations"})
    pd.DataFrame(rows).to_csv(OUT / "feature_correspondence.csv", index=False)
    pd.DataFrame([{"feature_name": n, "column": "k__" + n, "family": family(n)}
                  for n in k]).to_csv(OUT / "kinect_feature_manifest.csv", index=False)
    pd.DataFrame([{"feature_name": n, "column": "q__" + n, "family": family(n)}
                  for n in q]).to_csv(OUT / "qualisys_feature_manifest.csv", index=False)
    pd.DataFrame([r for r in rows if r["family"] == "joint_angle"]).to_csv(
        OUT / "common_biomechanical_features.csv", index=False)
    print({"shared_formula_features": len(rows),
           "common_joint_angle_summaries": sum(r["family"] == "joint_angle" for r in rows),
           "anatomical_anchors": len(mapping)})


if __name__ == "__main__":
    main()

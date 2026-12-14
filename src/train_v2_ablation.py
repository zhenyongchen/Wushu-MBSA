"""Post-hoc diagnostic feature-family ablations; not confirmatory selection."""
import numpy as np
import pandas as pd
from src.data.umons import ratings_from_metadata
from .train_v2_features import aggregate, fit_predict_nested


def family(column):
    name = column.split("__", 1)[1]
    if name in {"duration_s", "median_frame_interval_s", "frame_count"}:
        return "duration"
    if name in {"joint_valid_fraction", "gap_fraction_over_1p5x"} or "spike_fraction" in name:
        return "quality"
    if "torso_length" in name or "shoulder_width" in name or "hip_width" in name:
        return "body_size"
    return "kinematics"


def main():
    bank = pd.read_parquet("data_processed/umons_feature_bank_v2.parquet")
    ratings = ratings_from_metadata("external/UMONS-TAICHI/Metadata.txt")
    ids = sorted(ratings)
    y = np.array([ratings[s] for s in ids])
    all_columns = sorted(c for c in bank if c.startswith(("k__", "q__")) and c != "k__frame_count"
                         and c != "q__frame_count")
    selections = {"full": all_columns,
                  "without_duration": [c for c in all_columns if family(c) != "duration"],
                  "without_quality": [c for c in all_columns if family(c) != "quality"],
                  "without_body_size": [c for c in all_columns if family(c) != "body_size"],
                  "kinematics_only": [c for c in all_columns if family(c) == "kinematics"],
                  "body_size_only": [c for c in all_columns if family(c) == "body_size"]}
    records = []
    for name, columns in selections.items():
        x = aggregate(bank, ids, columns, "all_median")
        for held, subject in enumerate(ids):
            score, alpha = fit_predict_nested(x, y, held, [0.1, 1., 10., 100., 1000.])
            records.append({"ablation": name, "participant_id": subject,
                            "rating": y[held], "prediction": score,
                            "selected_alpha": alpha, "n_features_per_gesture": len(columns)})
    frame = pd.DataFrame(records)
    frame["absolute_error"] = abs(frame.rating - frame.prediction)
    frame.to_csv("reports/v2_feature_ablation_predictions.csv", index=False)
    metrics = frame.groupby("ablation").apply(
        lambda f: pd.Series({"MAE": f.absolute_error.mean(),
                             "RMSE": np.sqrt(np.mean((f.rating-f.prediction)**2)),
                             "n_features_per_gesture": f.n_features_per_gesture.iloc[0]}),
        include_groups=False)
    metrics.to_csv("reports/v2_feature_ablation_metrics.csv")
    print(metrics.to_string())


if __name__ == "__main__":
    main()

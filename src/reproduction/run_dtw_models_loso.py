"""Seven fixed Table S1 models with training-only Bafa DTW references."""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from .pang2025_models import MODEL_ORDER, make_model
from .metrics import evaluate


def main():
    t0 = time.perf_counter()
    out = Path("reports/reproduction")
    full = pd.read_parquet("data_processed/pang2025_feature_metadata.parquet")
    meta = full.loc[full.gesture_id.between(6, 13)].reset_index(drop=True)
    y, groups = meta.rating.to_numpy(float), meta.participant_id.to_numpy()
    rows = []
    for held in sorted(set(groups)):
        x = np.load(f"data_processed/pang2025_dtw_loso_bafa/held_{held}.npy")
        train, test = groups != held, groups == held
        for name in MODEL_ORDER:
            model = make_model(name)
            model.fit(x[train], y[train])
            prediction = model.predict(x[test])
            for i, pred in zip(np.flatnonzero(test), prediction):
                rows.append({"sample_id": meta.sample_id.iloc[i], "participant_id": held,
                             "gesture_id": int(meta.gesture_id.iloc[i]), "rating": y[i],
                             "prediction": float(pred), "model": name,
                             "reference_mode": "training_highest_per_gesture"})
        print(held, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "dtw_all_models_recording_predictions_bafa.csv", index=False)
    people = frame.groupby(["model", "participant_id"], as_index=False).agg(
        rating=("rating", "first"), prediction=("prediction", "mean"))
    people["absolute_error"] = abs(people.rating-people.prediction)
    people.to_csv(out / "dtw_all_models_subject_predictions_bafa.csv", index=False)
    metrics = []
    for name, d in people.groupby("model"):
        metrics.append({"model": name, "cohort": "bafa1376_inferred",
                        "reference_mode": "training_highest_per_gesture", "aggregation": "recording_mean",
                        **evaluate(d.rating, d.prediction)})
    pd.DataFrame(metrics).to_csv(out / "dtw_all_models_metrics_bafa.csv", index=False)
    (out / "dtw_all_models_runtime_bafa.txt").write_text(f"wall_seconds={time.perf_counter()-t0:.3f}\n")
    print(pd.DataFrame(metrics)[["model","MAE","RMSE"]].to_string(index=False))


if __name__ == "__main__":
    main()

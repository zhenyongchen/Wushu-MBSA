"""Prespecified RF/bagging seed variation under strict Bafa LOSO."""
import numpy as np
import pandas as pd
from .pang2025_models import make_model
from .metrics import evaluate


def main():
    full = pd.read_parquet("data_processed/pang2025_feature_metadata.parquet")
    x = np.load("data_processed/pang2025_uniform32_angles.npy").reshape(len(full), -1)
    selected = full.gesture_id.between(6, 13).to_numpy()
    meta, x = full.loc[selected].reset_index(drop=True), x[selected]
    y, groups = meta.rating.to_numpy(float), meta.participant_id.to_numpy()
    records = []
    for name in ("random_forest", "bagging"):
        for seed in (2025, 2026, 2027):
            for held in sorted(set(groups)):
                train, test = groups != held, groups == held
                model = make_model(name, seed=seed, n_jobs=1)
                model.fit(x[train], y[train])
                records.append({"model": name, "seed": seed, "participant_id": held,
                                "rating": y[test][0],
                                "prediction": float(model.predict(x[test]).mean())})
            print(name, seed, flush=True)
    frame = pd.DataFrame(records)
    frame["absolute_error"] = abs(frame.rating-frame.prediction)
    frame.to_csv("reports/reproduction/seed_predictions_bafa.csv", index=False)
    metrics = []
    for (name, seed), d in frame.groupby(["model", "seed"]):
        metrics.append({"model": name, "seed": seed, "aggregation": "recording_mean",
                        **evaluate(d.rating, d.prediction)})
    pd.DataFrame(metrics).to_csv("reports/reproduction/seed_metrics_bafa.csv", index=False)
    averaged = frame.groupby(["model", "participant_id"], as_index=False).agg(
        rating=("rating", "first"), prediction=("prediction", "mean"))
    averaged.to_csv("reports/reproduction/seed_averaged_predictions_bafa.csv", index=False)
    combined = []
    for name, d in averaged.groupby("model"):
        combined.append({"model": name, "seeds": "2025,2026,2027",
                         **evaluate(d.rating, d.prediction)})
    pd.DataFrame(combined).to_csv("reports/reproduction/seed_averaged_metrics_bafa.csv", index=False)
    print(pd.DataFrame(metrics)[["model", "seed", "MAE"]].to_string(index=False))


if __name__ == "__main__":
    main()

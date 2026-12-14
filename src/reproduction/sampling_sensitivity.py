"""Prespecified uniform 16–56 point sensitivity, fixed Lasso, strict LOSO."""
from pathlib import Path
import numpy as np
import pandas as pd
from .pang2025_alignment import uniform_sample
from .pang2025_models import make_model
from .metrics import evaluate


def main():
    out = Path("reports/reproduction")
    full = pd.read_parquet("data_processed/pang2025_feature_metadata.parquet")
    selected = full.gesture_id.between(6, 13).to_numpy()
    meta = full.loc[selected].reset_index(drop=True)
    positions = np.flatnonzero(selected)
    raw = np.load("data_processed/pang2025_full_angles.npz")
    angles, offsets = raw["angles"], raw["offsets"]
    y, groups = meta.rating.to_numpy(float), meta.participant_id.to_numpy()
    rows, metrics = [], []
    for points in (16, 24, 32, 40, 48, 56):
        x = np.stack([uniform_sample(angles[offsets[i]:offsets[i+1]], points).ravel()
                      for i in positions])
        person_rows = []
        for held in sorted(set(groups)):
            train, test = groups != held, groups == held
            model = make_model("lasso")
            model.fit(x[train], y[train])
            prediction = float(model.predict(x[test]).mean())
            person_rows.append((held, y[test][0], prediction))
            rows.append({"sample_points": points, "participant_id": held,
                         "rating": y[test][0], "prediction": prediction})
        p = np.asarray([[r[1], r[2]] for r in person_rows])
        metrics.append({"sample_points": points, "cohort": "bafa1376_inferred",
                        "model": "fixed_lasso", **evaluate(p[:,0], p[:,1])})
    pd.DataFrame(rows).to_csv(out / "sampling_sensitivity_predictions_bafa.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "sampling_sensitivity_metrics_bafa.csv", index=False)
    print(pd.DataFrame(metrics)[["sample_points", "MAE", "RMSE"]].to_string(index=False))


if __name__ == "__main__":
    main()

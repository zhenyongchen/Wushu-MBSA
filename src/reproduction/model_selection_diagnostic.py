"""Same 18-angle Bafa features: fixed versus nested Lasso alpha."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from .metrics import evaluate


def main():
    full = pd.read_parquet("data_processed/pang2025_feature_metadata.parquet")
    x = np.load("data_processed/pang2025_uniform32_angles.npy").reshape(len(full), -1)
    chosen = full.gesture_id.between(6, 13).to_numpy()
    meta, x = full.loc[chosen].reset_index(drop=True), x[chosen]
    y, groups = meta.rating.to_numpy(float), meta.participant_id.to_numpy()
    ids = sorted(set(groups))
    rows = []
    grid = (0.1, 1., 10.)
    for held in ids:
        development = [s for s in ids if s != held]
        errors = []
        for alpha in grid:
            inner = []
            for validation in development:
                train = (groups != held) & (groups != validation)
                test = groups == validation
                model = Lasso(alpha=alpha, max_iter=1000, tol=.0001)
                model.fit(x[train], y[train])
                inner.append(abs(float(model.predict(x[test]).mean())-y[test][0]))
            errors.append(np.mean(inner))
        alpha = grid[int(np.argmin(errors))]
        train, test = groups != held, groups == held
        model = Lasso(alpha=alpha, max_iter=1000, tol=.0001)
        model.fit(x[train], y[train])
        rows.append({"participant_id": held, "rating": y[test][0],
                     "prediction": float(model.predict(x[test]).mean()),
                     "selected_alpha": alpha, "inner_MAE": min(errors)})
    frame = pd.DataFrame(rows)
    frame["absolute_error"] = abs(frame.rating-frame.prediction)
    frame.to_csv("reports/reproduction/nested_lasso_subject_predictions_bafa.csv", index=False)
    pd.DataFrame([{"model": "nested_lasso_same_angles", "cohort": "bafa1376_inferred",
                   "aggregation": "recording_mean", **evaluate(frame.rating, frame.prediction)}]).to_csv(
                       "reports/reproduction/nested_lasso_metrics_bafa.csv", index=False)
    print(pd.read_csv("reports/reproduction/nested_lasso_metrics_bafa.csv").to_string(index=False))


if __name__ == "__main__":
    main()

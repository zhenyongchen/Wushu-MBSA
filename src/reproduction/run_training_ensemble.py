"""Nested practitioner LOSO ensemble with paper Eq. 6–8 weights.

All seven base regressors use fixed Table S1 settings. Inner practitioner
held-outs set RMSE weights; outer person's rating never sets weights.
"""
from pathlib import Path
import argparse
import time
import numpy as np
import pandas as pd
from .pang2025_models import MODEL_ORDER, make_model
from .pang2025_ensemble import adaptive_weights
from .metrics import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["complete", "bafa"], default="complete")
    args = parser.parse_args()
    suffix = "_bafa" if args.cohort == "bafa" else ""
    cohort_name = "bafa1376_inferred" if suffix else "complete1815"
    t0 = time.perf_counter()
    out = Path("reports/reproduction")
    meta = pd.read_parquet("data_processed/pang2025_feature_metadata.parquet")
    x = np.load("data_processed/pang2025_uniform32_angles.npy").reshape(len(meta), -1)
    if suffix:
        selected = meta.gesture_id.between(6, 13).to_numpy()
        meta, x = meta.loc[selected].reset_index(drop=True), x[selected]
    y, groups = meta.rating.to_numpy(float), meta.participant_id.to_numpy()
    ids = sorted(set(groups))
    rows, weights_rows = [], []
    for outer in ids:
        development = [s for s in ids if s != outer]
        inner_true = []
        inner_pred = []
        for validation in development:
            train = (groups != outer) & (groups != validation)
            test = groups == validation
            predictions = []
            for name in MODEL_ORDER:
                model = make_model(name)
                model.fit(x[train], y[train])
                predictions.append(float(model.predict(x[test]).mean()))
            inner_pred.append(predictions)
            inner_true.append(y[test][0])
        inner_pred, inner_true = np.asarray(inner_pred), np.asarray(inner_true)
        inner_rmse = np.sqrt(np.mean((inner_pred-inner_true[:, None])**2, axis=0))
        weights = adaptive_weights(inner_rmse)
        train, test = groups != outer, groups == outer
        outer_pred = []
        for name in MODEL_ORDER:
            model = make_model(name)
            model.fit(x[train], y[train])
            outer_pred.append(model.predict(x[test]))
        outer_pred = np.stack(outer_pred, axis=1)
        for i, name in enumerate(MODEL_ORDER):
            weights_rows.append({"held_out": outer, "model": name,
                                 "inner_practitioner_RMSE": inner_rmse[i], "weight": weights[i]})
        for ix, pred in zip(np.flatnonzero(test), outer_pred @ weights):
            rows.append({"participant_id": outer, "sample_id": meta.sample_id.iloc[ix],
                         "gesture_id": int(meta.gesture_id.iloc[ix]), "rating": y[ix],
                         "prediction": float(pred), "model": "training_only_adaptive_ensemble"})
        pd.DataFrame(rows).to_csv(out / f"training_ensemble_predictions{suffix}_partial.csv", index=False)
        pd.DataFrame(weights_rows).to_csv(out / f"ensemble_weights{suffix}_partial.csv", index=False)
        print(outer, flush=True)
    pd.DataFrame(weights_rows).to_csv(out / f"ensemble_weights{suffix}.csv", index=False)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / f"training_ensemble_recording_predictions{suffix}.csv", index=False)
    part = frame.groupby("participant_id", as_index=False).agg(rating=("rating", "first"),
                                                             prediction=("prediction", "mean"))
    part["absolute_error"] = abs(part.rating-part.prediction)
    part.to_csv(out / f"training_ensemble_subject_predictions{suffix}.csv", index=False)
    metrics = evaluate(part.rating, part.prediction)
    pd.DataFrame([{"model": "training_only_adaptive_ensemble", "cohort": cohort_name,
                   "aggregation": "recording_mean", **metrics}]).to_csv(out / f"training_ensemble_metrics{suffix}.csv", index=False)
    (out / f"ensemble_runtime{suffix}.txt").write_text(f"wall_seconds={time.perf_counter()-t0:.3f}\n")
    print(metrics)


if __name__ == "__main__":
    main()

"""Released-code-style global LOO RMSE weighting; explicitly leaky diagnostic."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .pang2025_models import MODEL_ORDER
from .pang2025_ensemble import adaptive_weights
from .metrics import evaluate


def main():
    print("loading historical model predictions", flush=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--representation", choices=["uniform", "global_dtw"], default="uniform")
    args = parser.parse_args()
    suffix = "_dtw" if args.representation == "global_dtw" else ""
    out = Path("reports/reproduction")
    tables = []
    for name in MODEL_ORDER:
        print("reading", name, flush=True)
        path = out / (("sample_dtw_lasso_predictions_bafa.csv" if suffix else
                       "sample_loo_predictions_bafa.csv") if name == "lasso" else
                      f"sample_loo_{name}_predictions_bafa{suffix}.csv")
        d = pd.read_csv(path)
        if len(d) != 1376 or not d.sample_id.is_unique:
            raise ValueError(f"Incomplete {name} sample predictions")
        tables.append(d.sort_values("sample_id").reset_index(drop=True))
    ids = tables[0].sample_id
    if any(not d.sample_id.equals(ids) for d in tables):
        raise ValueError("Model predictions not aligned by sample")
    y = tables[0].rating.to_numpy(float)
    p = np.stack([d.prediction.to_numpy(float) for d in tables], axis=1)
    rmse = np.sqrt(np.mean((p-y[:, None])**2, axis=0))
    weights = adaptive_weights(rmse)
    print("weights computed", flush=True)
    pd.DataFrame({"model": MODEL_ORDER, "global_outer_LOO_RMSE": rmse,
                  "published_style_weight": weights,
                  "uses_outer_test_labels": True}).to_csv(
                      out / f"ensemble_weights_published_style_bafa{suffix}.csv", index=False)
    predictions = tables[0][["sample_id", "participant_id", "gesture_id", "rating"]].copy()
    predictions["prediction"] = p @ weights
    predictions["model"] = "published_style_adaptive_leaky"
    predictions.to_csv(out / f"published_style_adaptive_predictions_bafa{suffix}.csv", index=False)
    pd.DataFrame([{"model": "published_style_adaptive_leaky", "cohort": "bafa1376_inferred",
                   "representation": "global_reference_dtw32" if suffix else "uniform32",
                   "unit": "recording", **evaluate(y, predictions.prediction)}]).to_csv(
                       out / f"published_style_adaptive_metrics_bafa{suffix}.csv", index=False)
    people = predictions.groupby("participant_id", as_index=False).agg(
        rating=("rating", "first"), prediction=("prediction", "mean"))
    people.to_csv(out / f"published_style_adaptive_subject_predictions_bafa{suffix}.csv", index=False)
    print(pd.read_csv(out / f"published_style_adaptive_metrics_bafa{suffix}.csv").to_string(index=False))


if __name__ == "__main__":
    main()

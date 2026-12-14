"""Fixed Table S1 uniform-sampling practitioner LOSO, all 1,815 clips."""
from pathlib import Path
import argparse
import time
import numpy as np
import pandas as pd
from .pang2025_models import MODEL_ORDER, make_model
from .metrics import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["complete", "bafa"], default="complete")
    args = parser.parse_args()
    suffix = "_bafa" if args.cohort == "bafa" else ""
    cohort_name = "bafa1376_inferred" if suffix else "complete1815"
    print("loading uniform feature cache", flush=True)
    t0 = time.perf_counter()
    out = Path("reports/reproduction")
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_parquet("data_processed/pang2025_feature_metadata.parquet")
    x = np.load("data_processed/pang2025_uniform32_angles.npy").reshape(len(meta), -1)
    if suffix:
        selected = meta.gesture_id.between(6, 13).to_numpy()
        meta, x = meta.loc[selected].reset_index(drop=True), x[selected]
    # All features are finite in this versioned cache; no scaler or clipping.
    assert np.isfinite(x).all() and meta.sample_id.is_unique
    y = meta.rating.to_numpy(float)
    groups = meta.participant_id.to_numpy()
    rows = []
    for held in sorted(set(groups)):
        train, test = groups != held, groups == held
        for model_name in MODEL_ORDER:
            print("fitting", held, model_name, flush=True)
            model = make_model(model_name)
            model.fit(x[train], y[train])
            predictions = model.predict(x[test])
            for ix, pred in zip(np.flatnonzero(test), predictions):
                rows.append({"participant_id": held, "sample_id": meta.sample_id.iloc[ix],
                             "gesture_id": int(meta.gesture_id.iloc[ix]), "rating": y[ix],
                             "model": model_name, "prediction": float(pred),
                             "representation": "uniform32", "cohort": cohort_name})
            print(held, model_name, flush=True)
        pd.DataFrame(rows).to_csv(out / f"subject_recording_predictions{suffix}_partial.csv", index=False)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / f"subject_recording_predictions{suffix}.csv", index=False)
    practitioner = frame.groupby(["participant_id", "model"], as_index=False).agg(
        rating=("rating", "first"), prediction=("prediction", "mean"))
    practitioner["absolute_error"] = abs(practitioner.rating-practitioner.prediction)
    practitioner.to_csv(out / f"subject_predictions{suffix}.csv", index=False)
    metrics = []
    for name, part in practitioner.groupby("model"):
        metrics.append({"model": name, "aggregation": "recording_mean", "cohort": cohort_name,
                        **evaluate(part.rating, part.prediction)})
    pd.DataFrame(metrics).to_csv(out / f"subject_loso_metrics{suffix}.csv", index=False)
    (out / f"subject_loso_runtime{suffix}.txt").write_text(f"wall_seconds={time.perf_counter()-t0:.3f}\n")
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    main()

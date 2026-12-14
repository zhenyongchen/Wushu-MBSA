"""Full fixed-parameter historical sample LOO on the approximate 1,815 cohort."""
from pathlib import Path
import argparse
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from .pang2025_models import MODEL_ORDER, make_model
from .metrics import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["complete", "bafa"], default="complete")
    parser.add_argument("--models", default=",".join(n for n in MODEL_ORDER if n != "lasso"))
    parser.add_argument("--representation", choices=["uniform", "global_dtw"], default="uniform")
    args = parser.parse_args()
    suffix = "_bafa" if args.cohort == "bafa" else ""
    rep_suffix = "_dtw" if args.representation == "global_dtw" else ""
    cohort_name = "bafa1376_inferred" if suffix else "complete1815"
    t0 = time.perf_counter()
    out = Path("reports/reproduction")
    meta = pd.read_parquet("data_processed/pang2025_feature_metadata.parquet")
    x = np.load("data_processed/pang2025_uniform32_angles.npy").reshape(len(meta), -1)
    if suffix:
        selected = meta.gesture_id.between(6, 13).to_numpy()
        meta, x = meta.loc[selected].reset_index(drop=True), x[selected]
    if rep_suffix:
        if not suffix:
            raise ValueError("Global DTW cache exists only for Bafa")
        x = np.load("data_processed/pang2025_global_dtw32_angles_bafa.npy")
    y = meta.rating.to_numpy(float)
    existing = pd.read_csv(out / (f"sample_dtw_lasso_predictions{suffix}.csv" if rep_suffix else
                                   f"sample_loo_predictions{suffix}.csv"))
    existing["model"] = "lasso"
    records = [existing]
    selected_models = [n.strip() for n in args.models.split(",") if n.strip()]
    if any(n not in MODEL_ORDER for n in selected_models):
        raise ValueError("Unknown model in --models")
    for name in selected_models:
        if name == "lasso":
            continue
        file = out / f"sample_loo_{name}_predictions{suffix}{rep_suffix}.csv"
        previous = pd.read_csv(file) if file.exists() else pd.DataFrame()
        rows = previous.to_dict("records")
        def predict_one(i):
            train = np.ones(len(meta), dtype=bool)
            train[i] = False
            model = make_model(name, n_jobs=1)
            model.fit(x[train], y[train])
            return {"sample_id": meta.sample_id.iloc[i], "participant_id": meta.participant_id.iloc[i],
                         "gesture_id": int(meta.gesture_id.iloc[i]), "rating": y[i],
                         "prediction": float(model.predict(x[i:i+1])[0]),
                         "same_practitioner_in_training": True, "model": name,
                         "cohort": cohort_name, "representation": "global_reference_dtw32" if rep_suffix else "uniform32"}
        for start in range(len(rows), len(meta), 100):
            end = min(start+100, len(meta))
            workers = 24 if name in ("random_forest", "bagging") else 8
            batch = Parallel(n_jobs=workers, backend="loky")(
                delayed(predict_one)(i) for i in range(start, end))
            rows.extend(batch)
            pd.DataFrame(rows).to_csv(file, index=False)
            print(name, end, flush=True)
        result = pd.DataFrame(rows)
        result.to_csv(file, index=False)
        records.append(result)
    all_predictions = pd.concat(records, ignore_index=True)
    marker = "" if set(selected_models) == set(MODEL_ORDER)-{"lasso"} else "_partial"
    all_predictions.to_csv(out / f"sample_loo_all_predictions{suffix}{rep_suffix}{marker}.csv", index=False)
    metrics = []
    for name, data in all_predictions.groupby("model"):
        metrics.append({"model": name, "cohort": cohort_name, "representation":
                        "global_reference_dtw32" if rep_suffix else "uniform32",
                        "unit": "recording", **evaluate(data.rating, data.prediction)})
    pd.DataFrame(metrics).to_csv(out / f"sample_loo_all_metrics{suffix}{rep_suffix}{marker}.csv", index=False)
    (out / f"sample_loo_all_runtime{suffix}{rep_suffix}{marker}.txt").write_text(f"wall_seconds={time.perf_counter()-t0:.3f}\n")
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    main()

"""Historical sample-level leave-one-out, fixed Table S1 Lasso first pass.

Records sample overlap explicitly. Full seven-regressor historical run is a
separate pending cost; this module never relabels the single-model result.
"""
from pathlib import Path
import argparse
import time
import numpy as np
import pandas as pd
from .pang2025_models import make_model
from .metrics import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["complete", "bafa"], default="complete")
    args = parser.parse_args()
    suffix = "_bafa" if args.cohort == "bafa" else ""
    cohort_name = "bafa1376_inferred" if suffix else "complete1815"
    t0 = time.perf_counter()
    out = Path("reports/reproduction")
    out.mkdir(exist_ok=True, parents=True)
    meta = pd.read_parquet("data_processed/pang2025_feature_metadata.parquet")
    x = np.load("data_processed/pang2025_uniform32_angles.npy").reshape(len(meta), -1)
    if suffix:
        selected = meta.gesture_id.between(6, 13).to_numpy()
        meta, x = meta.loc[selected].reset_index(drop=True), x[selected]
    y = meta.rating.to_numpy(float)
    rows = []
    for i in range(len(meta)):
        train = np.ones(len(meta), dtype=bool)
        train[i] = False
        model = make_model("lasso")
        model.fit(x[train], y[train])
        rows.append({"sample_id": meta.sample_id.iloc[i],
                     "participant_id": meta.participant_id.iloc[i],
                     "gesture_id": int(meta.gesture_id.iloc[i]), "rating": y[i],
                     "prediction": float(model.predict(x[i:i+1])[0]),
                     "same_practitioner_in_training": bool(
                         (meta.participant_id.to_numpy()[train] == meta.participant_id.iloc[i]).any()),
                     "model": "lasso", "cohort": cohort_name, "representation": "uniform32"})
        if (i+1) % 100 == 0:
            pd.DataFrame(rows).to_csv(out / f"sample_loo_predictions{suffix}_partial.csv", index=False)
            print(i+1, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / f"sample_loo_predictions{suffix}.csv", index=False)
    metrics = pd.DataFrame([{"model": "lasso", "cohort": cohort_name,
                             "representation": "uniform32", "unit": "recording",
                             **evaluate(frame.rating, frame.prediction)}])
    metrics.to_csv(out / f"sample_loo_metrics{suffix}.csv", index=False)
    (out / f"sample_loo_runtime{suffix}.txt").write_text(f"wall_seconds={time.perf_counter()-t0:.3f}\n")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()

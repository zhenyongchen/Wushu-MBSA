"""Historical-style global highest-rating DTW references; leakage-sensitive."""
from pathlib import Path
import argparse
import time
import numpy as np
import pandas as pd
from .pang2025_alignment import uniform_sample, dtw_align_fast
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
    meta = pd.read_parquet("data_processed/pang2025_feature_metadata.parquet")
    meta["original_index"] = np.arange(len(meta))
    if suffix:
        meta = meta.loc[meta.gesture_id.between(6, 13)].reset_index(drop=True)
    raw = np.load("data_processed/pang2025_full_angles.npz")
    angles, offsets = raw["angles"], raw["offsets"]
    ref = {}
    refs = []
    for gesture in sorted(meta.gesture_id.unique()):
        choice = meta.loc[meta.gesture_id == gesture].sort_values(
            ["rating", "sample_id"], ascending=[False, True]).iloc[0]
        i = int(choice.original_index)
        ref[gesture] = uniform_sample(angles[offsets[i]:offsets[i+1]])
        refs.append({"gesture_id": gesture, "reference_sample_id": choice.sample_id,
                     "reference_practitioner": choice.participant_id,
                     "reference_rating": choice.rating,
                     "selection_uses_all_expertise_labels": True})
    pd.DataFrame(refs).to_csv(out / f"historical_global_reference_manifest{suffix}.csv", index=False)
    x = np.stack([dtw_align_fast(angles[offsets[int(meta.original_index.iloc[i])]:offsets[int(meta.original_index.iloc[i])+1]],
                                 ref[meta.gesture_id.iloc[i]])[0].ravel()
                  for i in range(len(meta))]).astype(np.float32)
    np.save(f"data_processed/pang2025_global_dtw32_angles{suffix}.npy", x)
    y = meta.rating.to_numpy(float)
    records = []
    for i in range(len(meta)):
        train = np.ones(len(meta), dtype=bool)
        train[i] = False
        model = make_model("lasso")
        model.fit(x[train], y[train])
        records.append({"sample_id": meta.sample_id.iloc[i],
                        "participant_id": meta.participant_id.iloc[i],
                        "gesture_id": int(meta.gesture_id.iloc[i]), "rating": y[i],
                        "prediction": float(model.predict(x[i:i+1])[0]),
                        "same_practitioner_in_training": True,
                        "held_sample_is_reference": meta.sample_id.iloc[i] in
                        {r["reference_sample_id"] for r in refs},
                        "global_reference_selection_uses_held_label": True})
        if (i+1) % 200 == 0:
            pd.DataFrame(records).to_csv(out / f"sample_dtw_lasso_predictions{suffix}_partial.csv", index=False)
            print(i+1, flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(out / f"sample_dtw_lasso_predictions{suffix}.csv", index=False)
    pd.DataFrame([{"model": "lasso", "cohort": cohort_name,
                   "representation": "global_reference_dtw32", "unit": "recording",
                   **evaluate(frame.rating, frame.prediction)}]).to_csv(
                       out / f"sample_dtw_lasso_metrics{suffix}.csv", index=False)
    (out / f"sample_dtw_lasso_runtime{suffix}.txt").write_text(f"wall_seconds={time.perf_counter()-t0:.3f}\n")
    print(evaluate(frame.rating, frame.prediction))


if __name__ == "__main__":
    main()

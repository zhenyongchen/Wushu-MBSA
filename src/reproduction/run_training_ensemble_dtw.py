"""Strict Bafa LOSO adaptive ensemble with fold-safe DTW references."""
from pathlib import Path
import time
import numpy as np
import pandas as pd

from .metrics import evaluate
from .pang2025_alignment import dtw_align_fast, uniform_sample
from .pang2025_ensemble import adaptive_weights
from .pang2025_models import MODEL_ORDER, make_model


def aligned_for_split(meta, angles, offsets, train_mask, use_mask):
    """Select gesture templates on `train_mask` and align `use_mask` only."""
    if np.any(train_mask & ~use_mask):
        raise ValueError("Template training rows must belong to the split")
    templates, refs = {}, []
    for gesture in sorted(meta.gesture_id.unique()):
        options = meta.loc[train_mask & meta.gesture_id.eq(gesture)]
        if options.empty:
            raise ValueError(f"No training reference for gesture {gesture}")
        selected = options.sort_values(["rating", "sample_id"],
                                       ascending=[False, True]).iloc[0]
        ix = int(selected.original_index)
        templates[gesture] = uniform_sample(angles[offsets[ix]:offsets[ix + 1]])
        refs.append(selected)
    x = np.full((len(meta), 32 * 18), np.nan, dtype=np.float32)
    for i in np.flatnonzero(use_mask):
        row = meta.iloc[i]
        ix = int(row.original_index)
        x[i] = dtw_align_fast(angles[offsets[ix]:offsets[ix + 1]],
                              templates[row.gesture_id])[0].ravel()
    if not np.isfinite(x[use_mask]).all():
        raise ValueError("Nonfinite aligned features")
    return x, refs


def main():
    t0 = time.perf_counter()
    out = Path("reports/reproduction")
    full = pd.read_parquet("data_processed/pang2025_feature_metadata.parquet")
    full["original_index"] = np.arange(len(full))
    meta = full.loc[full.gesture_id.between(6, 13)].reset_index(drop=True)
    source = np.load("data_processed/pang2025_full_angles.npz")
    angles, offsets = source["angles"], source["offsets"]
    groups, y = meta.participant_id.to_numpy(), meta.rating.to_numpy(float)
    ids = sorted(set(groups))
    records, weight_rows, reference_rows = [], [], []
    for outer in ids:
        development = groups != outer
        inner_true, inner_pred = [], []
        for validation in (s for s in ids if s != outer):
            train = development & (groups != validation)
            valid = groups == validation
            x, refs = aligned_for_split(meta, angles, offsets, train, train | valid)
            if any(ref.participant_id in (outer, validation) for ref in refs):
                raise ValueError("Inner validation reference leakage")
            for ref in refs:
                reference_rows.append({"outer_held_out": outer,
                                       "inner_validation": validation,
                                       "gesture_id": int(ref.gesture_id),
                                       "reference_sample_id": ref.sample_id,
                                       "reference_practitioner": ref.participant_id})
            predictions = []
            for name in MODEL_ORDER:
                model = make_model(name)
                model.fit(x[train], y[train])
                predictions.append(float(model.predict(x[valid]).mean()))
            inner_pred.append(predictions)
            inner_true.append(y[valid][0])
        inner_pred = np.asarray(inner_pred)
        inner_true = np.asarray(inner_true)
        rmse = np.sqrt(np.mean((inner_pred - inner_true[:, None]) ** 2, axis=0))
        weights = adaptive_weights(rmse)
        x = np.load(f"data_processed/pang2025_dtw_loso_bafa/held_{outer}.npy")
        test = groups == outer
        outer_pred = []
        for name in MODEL_ORDER:
            model = make_model(name)
            model.fit(x[development], y[development])
            outer_pred.append(model.predict(x[test]))
        weighted = np.stack(outer_pred, axis=1) @ weights
        for name, loss, weight in zip(MODEL_ORDER, rmse, weights):
            weight_rows.append({"held_out": outer, "model": name,
                                "inner_practitioner_RMSE": loss, "weight": weight})
        for ix, pred in zip(np.flatnonzero(test), weighted):
            records.append({"participant_id": outer, "sample_id": meta.sample_id.iloc[ix],
                            "gesture_id": int(meta.gesture_id.iloc[ix]),
                            "rating": y[ix], "prediction": float(pred),
                            "model": "training_only_adaptive_ensemble_dtw"})
        pd.DataFrame(records).to_csv(out / "training_ensemble_dtw_recording_predictions_bafa_partial.csv", index=False)
        pd.DataFrame(weight_rows).to_csv(out / "ensemble_dtw_weights_bafa_partial.csv", index=False)
        print(outer, flush=True)
    pd.DataFrame(reference_rows).to_csv(out / "ensemble_dtw_inner_reference_manifest_bafa.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(out / "ensemble_dtw_weights_bafa.csv", index=False)
    frame = pd.DataFrame(records)
    frame.to_csv(out / "training_ensemble_dtw_recording_predictions_bafa.csv", index=False)
    people = frame.groupby("participant_id", as_index=False).agg(
        rating=("rating", "first"), prediction=("prediction", "mean"))
    people["absolute_error"] = abs(people.rating - people.prediction)
    people["model"] = "training_only_adaptive_ensemble_dtw"
    people.to_csv(out / "training_ensemble_dtw_subject_predictions_bafa.csv", index=False)
    metrics = evaluate(people.rating, people.prediction)
    pd.DataFrame([{"model": "training_only_adaptive_ensemble_dtw",
                   "cohort": "bafa1376_inferred", "aggregation": "recording_mean",
                   "representation": "training_reference_dtw32", **metrics}]).to_csv(
                       out / "training_ensemble_dtw_metrics_bafa.csv", index=False)
    (out / "ensemble_dtw_runtime_bafa.txt").write_text(
        f"wall_seconds={time.perf_counter()-t0:.3f}\n")
    print(metrics)


if __name__ == "__main__":
    main()

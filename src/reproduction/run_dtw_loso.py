"""Training-fold highest-rated gesture templates and strict practitioner LOSO."""
from pathlib import Path
import argparse
import time
import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances
from .pang2025_alignment import uniform_sample, dtw_align_fast
from .pang2025_models import make_model
from .metrics import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["complete", "bafa"], default="complete")
    parser.add_argument("--reference", choices=["training_highest", "training_medoid", "global_highest"],
                        default="training_highest")
    args = parser.parse_args()
    suffix = "_bafa" if args.cohort == "bafa" else ""
    tag = "" if args.reference == "training_highest" else "_" + args.reference
    cohort_name = "bafa1376_inferred" if suffix else "complete1815"
    t0 = time.perf_counter()
    out = Path("reports/reproduction")
    out.mkdir(exist_ok=True, parents=True)
    cache = Path("data_processed/pang2025_dtw_loso" + suffix + tag)
    cache.mkdir(exist_ok=True, parents=True)
    meta = pd.read_parquet("data_processed/pang2025_feature_metadata.parquet")
    meta["original_index"] = np.arange(len(meta))
    if suffix:
        meta = meta.loc[meta.gesture_id.between(6, 13)].reset_index(drop=True)
    source = np.load("data_processed/pang2025_full_angles.npz")
    angles, offsets = source["angles"], source["offsets"]
    groups, gestures, y = meta.participant_id.to_numpy(), meta.gesture_id.to_numpy(), meta.rating.to_numpy(float)
    ids = sorted(set(groups))
    records, references, diagnostics = [], [], []
    for held in ids:
        train = groups != held
        template = {}
        for gesture in sorted(set(gestures)):
            eligible = (np.ones(len(meta), dtype=bool) if args.reference == "global_highest" else train)
            options = meta.loc[eligible & (gestures == gesture)]
            if options.empty:
                continue
            if args.reference == "training_medoid":
                candidates = np.stack([
                    uniform_sample(angles[offsets[int(row.original_index)]:offsets[int(row.original_index)+1]]).ravel()
                    for row in options.itertuples(index=False)])
                distances = pairwise_distances(np.nan_to_num(candidates), metric="euclidean")
                selected = options.iloc[int(np.argmin(distances.mean(axis=1)))]
            else:
                selected = options.sort_values(["rating", "sample_id"], ascending=[False, True]).iloc[0]
            idx = int(selected.original_index)
            template[gesture] = uniform_sample(angles[offsets[idx]:offsets[idx+1]])
            references.append({"held_out": held, "gesture_id": int(gesture),
                               "reference_sample_id": selected.sample_id,
                               "reference_practitioner": selected.participant_id,
                               "reference_rating": selected.rating,
                               "mode": args.reference,
                               "reference_is_held_out": selected.participant_id == held})
        x = np.empty((len(meta), 32*18), dtype=np.float32)
        for i in range(len(meta)):
            source_i = int(meta.original_index.iloc[i])
            seq = angles[offsets[source_i]:offsets[source_i+1]]
            if gestures[i] not in template:
                x[i] = np.nan
                continue
            aligned, dist = dtw_align_fast(seq, template[gestures[i]])
            x[i] = aligned.ravel()
            diagnostics.append({"held_out": held, "sample_id": meta.sample_id.iloc[i],
                                "gesture_id": int(gestures[i]), "dtw_distance": float(dist),
                                "input_frames": len(seq), "reference_frames": 32})
        np.save(cache / f"held_{held}.npy", x)
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite aligned features in fold {held}")
        model = make_model("lasso")
        model.fit(x[train], y[train])
        for ix in np.flatnonzero(~train):
            pred = float(model.predict(x[ix:ix+1])[0])
            records.append({"participant_id": held, "sample_id": meta.sample_id.iloc[ix],
                            "gesture_id": int(gestures[ix]), "rating": y[ix],
                            "prediction": pred, "model": "lasso_dtw_training_reference"})
        print(held, flush=True)
    pd.DataFrame(references).to_csv(out / f"reference_manifest{suffix}{tag}.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(out / f"alignment_diagnostics{suffix}{tag}.csv", index=False)
    frame = pd.DataFrame(records)
    frame.to_csv(out / f"dtw_subject_recording_predictions{suffix}{tag}.csv", index=False)
    part = frame.groupby("participant_id", as_index=False).agg(rating=("rating","first"),
                                                           prediction=("prediction","mean"))
    part["absolute_error"] = abs(part.rating-part.prediction)
    part.to_csv(out / f"dtw_subject_predictions{suffix}{tag}.csv", index=False)
    metrics = evaluate(part.rating, part.prediction)
    pd.DataFrame([{"model": "lasso_dtw_"+args.reference, "cohort": cohort_name,
                   "aggregation": "recording_mean", **metrics}]).to_csv(out / f"dtw_subject_loso_metrics{suffix}{tag}.csv", index=False)
    (out / f"dtw_runtime{suffix}{tag}.txt").write_text(f"wall_seconds={time.perf_counter()-t0:.3f}\n")
    print(metrics)


if __name__ == "__main__":
    main()

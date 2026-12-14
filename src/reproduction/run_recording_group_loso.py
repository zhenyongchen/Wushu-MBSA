"""Hold out all segments from one original T/C source clip at a time."""
from pathlib import Path
import numpy as np
import pandas as pd
from .pang2025_models import make_model
from .metrics import evaluate


def main():
    out = Path("reports/reproduction")
    meta = pd.read_parquet("data_processed/pang2025_feature_metadata.parquet")
    x = np.load("data_processed/pang2025_uniform32_angles.npy").reshape(len(meta), -1)
    selected = meta.gesture_id.between(6, 13).to_numpy()
    meta, x = meta.loc[selected].reset_index(drop=True), x[selected]
    y = meta.rating.to_numpy(float)
    original_group = meta.sample_id.str.extract(r"^(P\d{2}T\d{2}C\d{2})")[0].to_numpy()
    assert pd.notna(original_group).all()
    rows = []
    for group in sorted(set(original_group)):
        train, test = original_group != group, original_group == group
        model = make_model("lasso")
        model.fit(x[train], y[train])
        predictions = model.predict(x[test])
        for i, pred in zip(np.flatnonzero(test), predictions):
            rows.append({"sample_id": meta.sample_id.iloc[i], "participant_id": meta.participant_id.iloc[i],
                         "source_clip_group": group, "rating": y[i], "prediction": float(pred),
                         "same_practitioner_in_training": bool(
                             (meta.participant_id.to_numpy()[train] == meta.participant_id.iloc[i]).any())})
    frame = pd.DataFrame(rows)
    assert len(frame) == 1376 and frame.sample_id.is_unique
    frame.to_csv(out / "recording_group_loso_predictions_bafa.csv", index=False)
    pd.DataFrame([{"cohort": "bafa1376_inferred", "model": "lasso",
                   "protocol": "source_clip_group_LOO", "n_source_clip_groups": len(set(original_group)),
                   **evaluate(frame.rating, frame.prediction)}]).to_csv(
                       out / "recording_group_loso_metrics_bafa.csv", index=False)
    print(pd.read_csv(out / "recording_group_loso_metrics_bafa.csv").to_string(index=False))


if __name__ == "__main__":
    main()

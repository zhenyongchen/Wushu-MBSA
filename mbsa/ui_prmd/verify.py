"""Verify sample lineage, outer predictions and reported UI-PRMD metrics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from mbsa.ui_prmd.run_benchmark import measure


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "mbsa/ui_prmd/results"


def main() -> None:
    manifest = pd.read_csv(OUT / "sample_manifest.csv")
    predictions = pd.read_csv(OUT / "individual_predictions.csv")
    configurations = pd.read_csv(OUT / "fold_configurations.csv")
    assert len(manifest) == 1326 and manifest.sample_id.is_unique
    assert manifest.subject.nunique() == 10 and manifest.exercise.nunique() == 10
    assert len(configurations) == 30
    for row in configurations.itertuples():
        assert row.held_out_subject not in [int(v) for v in row.training_subjects.split(",")]
        assert len(row.training_subjects.split(",")) == 9
    result = pd.read_csv(OUT / "table1_main_comparison.csv").set_index("model")
    pang = pd.read_csv(OUT / "pang_adaptation_predictions.csv")
    mirfe = pd.read_csv(OUT / "mirfe_adaptation_predictions.csv")
    predictions = pd.concat([predictions, pang, mirfe], ignore_index=True)
    assert len(result) == 6
    for name, frame in predictions.groupby("model"):
        assert len(frame) == len(manifest) and frame.sample_id.is_unique
        merged = frame.merge(manifest[["sample_id", "subject", "exercise", "score"]], on="sample_id", validate="one_to_one")
        assert len(merged) == 1326
        assert np.array_equal(merged.subject_x, merged.subject_y)
        assert np.allclose(merged.actual, merged.score)
        observed = measure(frame.actual.to_numpy(), frame.prediction.to_numpy())
        for key, value in observed.items():
            assert np.isclose(result.loc[name, key], value, equal_nan=True)
    for path in OUT.glob("models/subject_*_ridge.joblib"):
        assert path.stat().st_size > 0
    assert len(list(OUT.glob("models/subject_*_ridge.joblib"))) == 30
    assert len(list(OUT.glob("models/pang_adaptation/*.joblib"))) == 70
    assert len(list(OUT.glob("models/mirfe_adaptation/*.joblib"))) == 10
    bank = pd.read_parquet(OUT / "feature_bank.parquet")
    assert bank.sample_id.equals(manifest.sample_id)
    one_hot = pd.get_dummies(manifest.exercise, prefix="exercise", dtype=float).to_numpy()
    ridge_columns = {"Kinect-only": [c for c in bank if c.startswith("kinect_")],
                     "Vicon-only": [c for c in bank if c.startswith("vicon_")],
                     "Wushu-MBSA paired concatenation": [c for c in bank if c.startswith(("kinect_", "vicon_"))]}
    for model_name, cols in ridge_columns.items():
        slug = {"Kinect-only": "kinect", "Vicon-only": "vicon",
                "Wushu-MBSA paired concatenation": "paired"}[model_name]
        x = np.column_stack((one_hot, bank[cols].to_numpy(float)))
        for subject in range(1, 11):
            mask = manifest.subject.to_numpy() == subject
            fitted = joblib.load(OUT / "models" / f"subject_{subject:02d}_{slug}_ridge.joblib")
            restored = np.clip(fitted.predict(x[mask]), 0, 1)
            saved = predictions[(predictions.model == model_name) & (predictions.subject == subject)].set_index("sample_id").loc[
                manifest.sample_id[mask], "prediction"].to_numpy()
            assert np.allclose(restored, saved, atol=1e-10)
    files = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name != "verification_manifest.json":
            files.append({"file": str(path.relative_to(OUT)).replace("\\", "/"),
                          "bytes": path.stat().st_size,
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (OUT / "verification_manifest.json").write_text(json.dumps({"files": files}, indent=2) + "\n")
    print(f"Verified {len(result)} models, 1,326 predictions per model, 110 fold models, {len(files)} hashed files")


if __name__ == "__main__":
    main()

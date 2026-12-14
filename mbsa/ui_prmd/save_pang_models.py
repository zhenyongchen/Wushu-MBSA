"""Persist the already evaluated Pang-style outer-fold refits."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from mbsa.ui_prmd.run_pang_adaptation import MODEL_ORDER, model


OUT = Path(__file__).resolve().parent / "results"


def main() -> None:
    manifest = pd.read_csv(OUT / "sample_manifest.csv")
    bank = pd.read_parquet(OUT / "feature_bank.parquet")
    scores = pd.read_csv(OUT / "pang_adaptation_predictions.csv").set_index("sample_id")
    weights = pd.read_csv(OUT / "pang_adaptation_weights.csv")
    cols = [c for c in bank if c.startswith("vicon_angles_")]
    x = np.column_stack([pd.get_dummies(manifest.exercise, dtype=float).to_numpy(), bank[cols].to_numpy(float)])
    y = manifest.score.to_numpy(float)
    subjects = manifest.subject.to_numpy(int)
    dest = OUT / "models/pang_adaptation"
    dest.mkdir(parents=True, exist_ok=True)
    for held in range(1, 11):
        train, test = subjects != held, subjects == held
        outputs = []
        for name in MODEL_ORDER:
            fitted = model(name).fit(x[train], y[train])
            joblib.dump(fitted, dest / f"subject_{held:02d}_{name}.joblib", compress=3)
            outputs.append(fitted.predict(x[test]))
        w = weights[weights.held_out_subject == held].set_index("component").loc[list(MODEL_ORDER), "adaptive_weight"].to_numpy()
        recovered = np.clip(np.column_stack(outputs) @ w, 0, 1)
        saved = scores.loc[manifest.sample_id[test], "prediction"].to_numpy()
        assert np.allclose(recovered, saved, atol=1e-10), held
        print(f"Verified Pang-style saved models: {held}/10", flush=True)


if __name__ == "__main__":
    main()

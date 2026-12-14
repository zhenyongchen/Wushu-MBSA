"""Training-only seven-regressor Pang-style ensemble on UI-PRMD Vicon angles."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.reproduction.pang2025_ensemble import adaptive_weights
from src.reproduction.pang2025_models import MODEL_ORDER, make_model


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "mbsa/ui_prmd/results"
SEED = 20261129


def model(name: str):
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(), make_model(name, seed=SEED, n_jobs=1))


def main() -> None:
    (OUT / "models/pang_adaptation").mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(OUT / "sample_manifest.csv")
    bank = pd.read_parquet(OUT / "feature_bank.parquet")
    assert bank.sample_id.equals(manifest.sample_id)
    columns = [c for c in bank if c.startswith("vicon_angles_")]
    x = np.column_stack([pd.get_dummies(manifest.exercise, dtype=float).to_numpy(), bank[columns].to_numpy(float)])
    y = manifest.score.to_numpy(float)
    subjects = manifest.subject.to_numpy(int)
    predictions, weights = [], []
    start = time.perf_counter()
    for held in range(1, 11):
        train = np.flatnonzero(subjects != held)
        test = np.flatnonzero(subjects == held)
        inner_predictions = np.full((len(train), len(MODEL_ORDER)), np.nan)
        for inner_train, inner_val in GroupKFold(3).split(x[train], y[train], subjects[train]):
            assert not set(subjects[train[inner_train]]) & set(subjects[train[inner_val]])
            for j, name in enumerate(MODEL_ORDER):
                fitted = model(name).fit(x[train[inner_train]], y[train[inner_train]])
                inner_predictions[inner_val, j] = fitted.predict(x[train[inner_val]])
        assert np.isfinite(inner_predictions).all()
        rmse = np.sqrt(np.mean((inner_predictions-y[train, None])**2, axis=0))
        adaptive = adaptive_weights(rmse)
        outputs = []
        for name in MODEL_ORDER:
            fitted = model(name).fit(x[train], y[train])
            joblib.dump(fitted, OUT / "models/pang_adaptation" / f"subject_{held:02d}_{name}.joblib", compress=3)
            outputs.append(fitted.predict(x[test]))
        test_predictions = np.column_stack(outputs)
        final = np.clip(test_predictions @ adaptive, 0, 1)
        for name, error, weight in zip(MODEL_ORDER, rmse, adaptive):
            weights.append({"held_out_subject": held, "component": name,
                            "inner_RMSE": float(error), "adaptive_weight": float(weight)})
        for idx, value in zip(test, final):
            predictions.append({"sample_id": manifest.sample_id.iloc[idx], "subject": held,
                                "exercise": int(manifest.exercise.iloc[idx]),
                                "condition": manifest.condition.iloc[idx], "actual": y[idx],
                                "prediction": float(value), "model": "Pang-style ensemble (Vicon angles)"})
        print(f"Pang-style fold {held}/10 completed", flush=True)
    pd.DataFrame(predictions).to_csv(OUT / "pang_adaptation_predictions.csv", index=False)
    pd.DataFrame(weights).to_csv(OUT / "pang_adaptation_weights.csv", index=False)
    (OUT / "pang_runtime.json").write_text(json.dumps({"seconds": time.perf_counter()-start,
                                                         "method": "seven released sklearn regressors; subject-grouped inner RMSE adaptive weights; Vicon-angle summary adaptation"}, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Training-only morphology correction inspired by the existing MIRFE adapter."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from mbsa.ui_prmd.run_benchmark import CFG, fit_ridge


OUT = Path(__file__).resolve().parent / "results"
# Vakanski et al. 2018, Table 3; centimeters. No score or test fold fitting.
HEIGHT_CM = {1: 169.0, 2: 180.0, 3: 169.5, 4: 178.5, 5: 185.5,
             6: 164.6, 7: 166.1, 8: 170.5, 9: 164.0, 10: 174.2}


def correct(x: np.ndarray, subjects: np.ndarray, exercises: np.ndarray, fit: np.ndarray) -> tuple[np.ndarray, dict]:
    """Residualize feature/height trends using training subject-exercise means."""
    output = x.copy()
    coefficients = {}
    for exercise in range(1, 11):
        selected = []
        for subject in sorted(set(subjects[fit])):
            mask = fit[(subjects[fit] == subject) & (exercises[fit] == exercise)]
            if len(mask):
                selected.append((subject, np.nanmean(x[mask], axis=0)))
        if len(selected) < 3:
            coefficients[str(exercise)] = [0.0] * x.shape[1]
            continue
        h = np.asarray([HEIGHT_CM[s] for s, _ in selected])
        values = np.stack([row for _, row in selected])
        values = np.where(np.isfinite(values), values, np.nanmedian(values, axis=0))
        centered = h - h.mean()
        beta = centered @ values / max(centered @ centered, 1e-8)
        for i in np.flatnonzero(exercises == exercise):
            output[i] = x[i] - beta * (HEIGHT_CM[subjects[i]] - h.mean())
        coefficients[str(exercise)] = beta.tolist()
    return output, coefficients


def main() -> None:
    manifest = pd.read_csv(OUT / "sample_manifest.csv")
    bank = pd.read_parquet(OUT / "feature_bank.parquet")
    assert bank.sample_id.equals(manifest.sample_id)
    columns = [c for c in bank if c.startswith("kinect_")]
    raw = bank[columns].to_numpy(float)
    exercise = manifest.exercise.to_numpy(int)
    subjects = manifest.subject.to_numpy(int)
    y = manifest.score.to_numpy(float)
    one_hot = pd.get_dummies(manifest.exercise, dtype=float).to_numpy()
    out = OUT / "models/mirfe_adaptation"
    out.mkdir(parents=True, exist_ok=True)
    predictions, folds = [], []
    for held in range(1, 11):
        fit = np.flatnonzero(subjects != held)
        test = np.flatnonzero(subjects == held)
        scores = []
        for alpha in CFG["ridge_alpha"]:
            errors = []
            for local_fit, local_val in GroupKFold(3).split(raw[fit], y[fit], subjects[fit]):
                tr, val = fit[local_fit], fit[local_val]
                corrected, _ = correct(raw, subjects, exercise, tr)
                design = np.column_stack([one_hot, corrected])
                predictor = fit_ridge(design[tr], y[tr], alpha)
                errors.extend(abs(y[val] - predictor.predict(design[val])))
            scores.append(np.mean(errors))
        alpha = CFG["ridge_alpha"][int(np.argmin(scores))]
        corrected, coefficients = correct(raw, subjects, exercise, fit)
        design = np.column_stack([one_hot, corrected])
        predictor = fit_ridge(design[fit], y[fit], alpha)
        prediction = np.clip(predictor.predict(design[test]), 0, 1)
        joblib.dump({"model": predictor, "height_coefficients": coefficients,
                     "feature_columns": columns, "training_subjects": sorted(set(subjects[fit])),
                     "alpha": alpha}, out / f"subject_{held:02d}.joblib", compress=3)
        folds.append({"held_out_subject": held, "selected_alpha": alpha, "inner_MAE": float(min(scores)),
                      "training_subjects": ",".join(map(str, sorted(set(subjects[fit]))))})
        for idx, value in zip(test, prediction):
            predictions.append({"sample_id": manifest.sample_id.iloc[idx], "subject": held,
                                "exercise": exercise[idx], "condition": manifest.condition.iloc[idx],
                                "actual": y[idx], "prediction": float(value),
                                "model": "MIRFE height-adjusted adaptation (Kinect)"})
        print(f"MIRFE adaptation fold {held}/10 completed", flush=True)
    pd.DataFrame(predictions).to_csv(OUT / "mirfe_adaptation_predictions.csv", index=False)
    pd.DataFrame(folds).to_csv(OUT / "mirfe_adaptation_folds.csv", index=False)
    (OUT / "mirfe_method.json").write_text(json.dumps({"interpretation": "Morphology correction adaptation of Tits et al.; not exact published method",
                                                        "height_source": "Vakanski et al. 2018 Table 3",
                                                        "outer": "LOSO", "inner": "three subject-grouped folds",
                                                        "selection": "training-only alpha", "features": "Kinect joint angle and position summaries"}, indent=2) + "\n")


if __name__ == "__main__":
    main()

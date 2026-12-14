"""Retrain V2 feature-concatenation variants with practitioner-grouped folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.umons import ratings_from_metadata
from src.reliability.feature_gate import comparable_keys
from src.train_v2_fusion import aggregate_subjects
from baselines.protocol import IDS


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "mbsa/results/ablations"
VARIANTS = ("complete", "without_temporal_dynamics", "without_gesture_aggregation",
            "without_standardization", "without_regularization", "without_biomechanical_descriptors")


def normalized_features(bank, fit_ids, keys):
    blocks = []
    training = bank.participant_id.isin(fit_ids)
    for prefix in ("k__", "q__"):
        array = bank[[prefix + name for name in keys]].to_numpy(float)
        values = array[training]
        median = np.nanmedian(values, axis=0)
        median[~np.isfinite(median)] = 0
        filled = np.where(np.isfinite(values), values, median)
        scale = np.maximum(np.nanmedian(abs(filled-median), axis=0)*1.4826, .01)
        blocks.append((np.where(np.isfinite(array), array, median)-median)/scale)
    return np.concatenate(blocks, axis=1)


def design(bank, fit_ids, keys, variant):
    if variant == "without_biomechanical_descriptors":
        return None
    features = normalized_features(bank, fit_ids, keys)
    if variant == "without_gesture_aggregation":
        output = []
        for person in IDS:
            rows = features[bank.participant_id.to_numpy() == person]
            output.append(np.nanmedian(rows, axis=0))
        return np.asarray(output)
    return aggregate_subjects(bank, features, IDS)


def predict(x, y, fit_index, held_index, alpha, variant):
    if x is None:
        return float(np.mean(y[fit_index]))
    median = np.nanmedian(x[fit_index], axis=0)
    median[~np.isfinite(median)] = 0
    filled = np.where(np.isfinite(x), x, median)
    if variant == "without_regularization":
        estimator = make_pipeline(StandardScaler(), LinearRegression())
    elif variant == "without_standardization":
        estimator = Ridge(alpha=alpha)
    else:
        estimator = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    estimator.fit(filled[fit_index], y[fit_index])
    return float(np.clip(estimator.predict(filled[[held_index]])[0], 0, 10))


def run_fold(bank, y, held, cfg, variant):
    held_index = IDS.index(held)
    development = [s for s in IDS if s != held]
    keys = comparable_keys(bank.columns)
    if variant == "without_temporal_dynamics":
        keys = [k for k in keys if not any(t in k for t in
                ("speed", "path_length", "asymmetry"))]
    if variant == "without_biomechanical_descriptors":
        keys = []
    alphas = cfg["ridge_alphas"] if variant not in ("without_regularization", "without_biomechanical_descriptors") else [None]
    errors = {a: [] for a in alphas}
    for valid in development:
        fit = [s for s in development if s != valid]
        x = design(bank, fit, keys, variant)
        for alpha in alphas:
            p = predict(x, y, [IDS.index(s) for s in fit], IDS.index(valid), alpha, variant)
            errors[alpha].append(abs(p - y[IDS.index(valid)]))
    alpha = min(alphas, key=lambda a: np.mean(errors[a]))
    x = design(bank, development, keys, variant)
    p = predict(x, y, [IDS.index(s) for s in development], held_index, alpha, variant)
    return {"variant": variant, "held_out": held, "rating": float(y[held_index]),
            "prediction": p, "absolute_error": abs(p-y[held_index]),
            "selected_alpha": alpha, "n_comparable_features_per_sensor": len(keys),
            "inner_validation_practitioners": 11}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, default="complete")
    parser.add_argument("--max-new-folds", type=int, default=12)
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "configs/v2_feature_fusion.yaml").read_text())
    bank = pd.read_parquet(ROOT / cfg["feature_bank"])
    bank = bank[bank.gesture_id.between(6,13)].copy()
    assert len(bank) == 1376
    ratings = ratings_from_metadata(ROOT / "external/UMONS-TAICHI/Metadata.txt")
    y = np.array([ratings[s] for s in IDS])
    folder = OUT / args.variant
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    for held in IDS:
        target = folder / f"{held}.json"
        if target.exists() or count >= args.max_new_folds:
            continue
        row = run_fold(bank, y, held, cfg, args.variant)
        target.write_text(json.dumps(row, indent=2) + "\n")
        print(args.variant, held, row["prediction"], flush=True)
        count += 1
    rows = [json.loads(path.read_text()) for path in sorted(folder.glob("P??.json"))]
    if rows:
        pd.DataFrame(rows).to_csv(folder / "practitioner_predictions.csv", index=False)
        print(len(rows), "of 12 folds")


if __name__ == "__main__":
    main()

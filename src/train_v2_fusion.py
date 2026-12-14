"""Nested LOSO matched-cohort feature-level reliability fusion."""
import time
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.data.umons import ratings_from_metadata
from src.reliability.feature_gate import FeatureReliability, comparable_keys


def transformed_rows(model, rows):
    k, _ = model._pair(rows, "kinect")
    q, _ = model._pair(rows, "qualisys")
    k_quality = ((1 - rows.k__gap_fraction_over_1p5x.fillna(1).to_numpy())
                 * (1 - rows.k__pelvis_speed_spike_fraction.fillna(1).to_numpy())
                 * rows.k__joint_valid_fraction.fillna(0).to_numpy()).clip(.05, 1)
    q_quality = ((1 - rows.q__pelvis_speed_spike_fraction.fillna(1).to_numpy())
                 * rows.q__joint_valid_fraction.fillna(0).to_numpy()).clip(.05, 1)
    fixed = (k_quality[:, None] * k + q_quality[:, None] * q) / (
        k_quality[:, None] + q_quality[:, None])
    return {"kinect": k, "qualisys": q,
            "equal_fusion": (k + q) / 2,
            "concatenation": np.concatenate([k, q], axis=1),
            "fixed_quality_fusion": fixed,
            "learned_feature_reliability": model.fuse(rows)}


def aggregate_subjects(rows, clip_features, ids):
    subjects = rows.participant_id.to_numpy()
    gestures = rows.gesture_id.to_numpy()
    output = []
    for subject in ids:
        slots = []
        for gesture in sorted(rows.gesture_id.unique()):
            selected = (subjects == subject) & (gestures == gesture)
            slots.append(np.median(clip_features[selected], axis=0) if selected.any()
                         else np.full(clip_features.shape[1], np.nan))
        output.append(np.concatenate(slots))
    return np.stack(output)


def score(x, y, train, held, alpha):
    medians = np.nanmedian(x[train], axis=0)
    medians[~np.isfinite(medians)] = 0
    filled = np.where(np.isfinite(x), x, medians)
    regressor = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    regressor.fit(filled[train], y[train])
    return float(np.clip(regressor.predict(filled[[held]])[0], 0, 10))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["complete", "bafa"], default="complete")
    args = parser.parse_args()
    suffix = "_bafa" if args.cohort == "bafa" else ""
    start = time.perf_counter()
    cfg = yaml.safe_load(Path("configs/v2_feature_fusion.yaml").read_text())
    bank = pd.read_parquet(cfg["feature_bank"])
    if suffix:
        bank = bank.loc[bank.gesture_id.between(6, 13)].copy()
    corruption = pd.read_parquet(cfg["corruption_bank"])
    keys = comparable_keys(bank.columns)
    ratings = ratings_from_metadata("external/UMONS-TAICHI/Metadata.txt")
    ids = sorted(ratings)
    y = np.array([ratings[s] for s in ids])
    methods = cfg["methods"]
    rows = []
    for outer, held in enumerate(ids):
        development = [s for s in ids if s != held]
        errors = {method: {alpha: [] for alpha in cfg["ridge_alphas"]} for method in methods}
        for valid_subject in development:
            inner_train = [s for s in development if s != valid_subject]
            reliability = FeatureReliability(cfg["reliability_ridge"]).fit(
                bank, corruption, inner_train, keys)
            transformed = transformed_rows(reliability, bank)
            train_indices = [ids.index(s) for s in inner_train]
            valid_index = ids.index(valid_subject)
            for method in methods:
                x = aggregate_subjects(bank, transformed[method], ids)
                for alpha in cfg["ridge_alphas"]:
                    prediction = score(x, y, train_indices, valid_index, alpha)
                    errors[method][alpha].append(abs(prediction - y[valid_index]))
        reliability = FeatureReliability(cfg["reliability_ridge"]).fit(
            bank, corruption, development, keys)
        transformed = transformed_rows(reliability, bank)
        train_indices = [ids.index(s) for s in development]
        for method in methods:
            alpha = min(cfg["ridge_alphas"], key=lambda value: np.mean(errors[method][value]))
            x = aggregate_subjects(bank, transformed[method], ids)
            prediction = score(x, y, train_indices, outer, alpha)
            rows.append({"participant_id": held, "model": method,
                         "rating": y[outer], "prediction": prediction,
                         "selected_alpha": alpha,
                         "reliability_training_subjects": ",".join(development),
                         "n_comparable_features": len(keys)})
        print(held, "complete", flush=True)
    result = pd.DataFrame(rows)
    result["absolute_error"] = abs(result.rating - result.prediction)
    result.to_csv(f"reports/v2_fusion_predictions{suffix}.csv", index=False)
    metrics = result.groupby("model").apply(
        lambda f: pd.Series({"MAE": f.absolute_error.mean(),
                             "RMSE": np.sqrt(np.mean((f.rating-f.prediction)**2))}),
        include_groups=False)
    metrics.to_csv(f"reports/v2_fusion_metrics{suffix}.csv")
    Path(f"reports/v2_fusion_runtime{suffix}.txt").write_text(f"wall_seconds={time.perf_counter()-start:.3f}\n")
    print(metrics.to_string())


if __name__ == "__main__":
    main()

"""Tits-style morphology-conditioned feature correction, adapted to UMONS.

UMONS metadata provide height, not the original feet-to-fingers morphology
measure. This is a declared adaptation, not an exact Tits reproduction.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.umons import ratings_from_metadata
from baselines.repetition import aggregate
from baselines.protocol import IDS, inner_group

ROOT = Path(__file__).resolve().parents[1]
ALPHAS = (0.1, 1., 10., 100.)


def heights():
    metadata = pd.read_csv(ROOT / "external/UMONS-TAICHI/Metadata.txt", sep="\t")
    result = dict(zip(metadata.ID, metadata["Height (cm)"] / 100.))
    assert set(IDS) <= set(result)
    return result


def corrected_bank(frame, columns, fit_ids, input_ids, height):
    """Fit gesture-wise mean/spread~height using fit practitioners only."""
    selected = frame[frame.participant_id.isin(input_ids)].copy()
    values = selected[columns].to_numpy(float).copy()
    for gesture in range(1, 14):
        training = frame[(frame.gesture_id == gesture)
                         & frame.participant_id.isin(fit_ids)]
        subject_stats = []
        for subject in fit_ids:
            rows = training[training.participant_id == subject][columns].to_numpy(float)
            if len(rows):
                subject_stats.append((subject, np.nanmean(rows, axis=0),
                                      np.nanstd(rows, axis=0)))
        if len(subject_stats) < 3:
            continue
        h = np.array([height[s] for s, _, _ in subject_stats])
        design = np.stack((np.ones(len(h)), h - h.mean()), axis=1)
        mean_array = np.stack([mean for _, mean, _ in subject_stats])
        sd_array = np.stack([sd for _, _, sd in subject_stats])
        mean_array = np.where(np.isfinite(mean_array), mean_array,
                              np.nanmedian(mean_array, axis=0))
        sd_array = np.where(np.isfinite(sd_array), sd_array,
                            np.nanmedian(sd_array, axis=0))
        mean_coef = np.linalg.lstsq(design, mean_array, rcond=None)[0]
        sd_coef = np.linalg.lstsq(design, sd_array, rcond=None)[0]
        positive_floor = np.maximum(np.nanmedian(sd_array, axis=0) * .05, 1e-6)
        for subject in input_ids:
            mask = (selected.participant_id == subject) & (selected.gesture_id == gesture)
            if not mask.any():
                continue
            x = values[mask.to_numpy()]
            individual_mean = np.nanmean(x, axis=0)
            individual_sd = np.nanstd(x, axis=0)
            design_test = np.array([1., height[subject] - h.mean()])
            predicted_mean = design_test @ mean_coef
            predicted_sd = np.maximum(design_test @ sd_coef, positive_floor)
            # Paper's morphology-residualized mean and relative spread.
            mean_residual = individual_mean - predicted_mean
            spread_ratio = individual_sd / predicted_sd
            standardized = (x - individual_mean) / np.maximum(individual_sd, 1e-6)
            corrected = standardized * spread_ratio + mean_residual
            values[mask.to_numpy()] = np.where(np.isfinite(corrected), corrected, x)
    selected.loc[:, columns] = values
    return selected


def predictor(alpha):
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(), Ridge(alpha=alpha))


def design(frame, ids, columns, fit_ids, height):
    corrected = corrected_bank(frame, columns, fit_ids, ids, height)
    matrix, coverage = aggregate(corrected, ids, columns, "median_mad")
    return matrix, coverage


def main():
    bank = pd.read_parquet(ROOT / "data_processed/umons_feature_bank_v2.parquet")
    assert len(bank) == 1815
    columns = sorted(c for c in bank if c.startswith("k__") and c != "k__frame_count")
    rating = ratings_from_metadata(ROOT / "external/UMONS-TAICHI/Metadata.txt")
    height = heights()
    results = []
    for index, held in enumerate(IDS):
        inner = inner_group(index)
        fit_ids = sorted(set(IDS) - {held} - set(inner))
        # One fixed grouped validation design, shared with V5. All morphology
        # coefficients, imputation and scaling exclude the inner practitioners.
        ids = fit_ids + inner
        matrix, _ = design(bank, ids, columns, fit_ids, height)
        x_train, x_val = matrix[:len(fit_ids)], matrix[len(fit_ids):]
        y_train = np.array([rating[s] for s in fit_ids])
        y_val = np.array([rating[s] for s in inner])
        scores = []
        for alpha in ALPHAS:
            model = predictor(alpha).fit(x_train, y_train)
            scores.append(float(np.mean(abs(model.predict(x_val) - y_val))))
        alpha = ALPHAS[int(np.argmin(scores))]
        development = sorted(set(IDS) - {held})
        final_ids = development + [held]
        matrix, coverage = design(bank, final_ids, columns, development, height)
        model = predictor(alpha).fit(matrix[:-1], [rating[s] for s in development])
        prediction = float(np.clip(model.predict(matrix[-1:])[0], 0, 10))
        results.append({"method": "Tits2017_MIRFE_height_proxy_plus_Ridge",
                        "held_out": held, "inner_validation": "|".join(inner),
                        "rating": rating[held], "prediction": prediction,
                        "absolute_error": abs(rating[held] - prediction),
                        "selected_alpha": alpha, "inner_validation_MAE": min(scores),
                        "n_gestures": int(coverage[-1].sum()),
                        "evaluation_unit": "practitioner",
                        "adaptation": "height_proxy_not_original_feet_to_fingers"})
        print(held, prediction, flush=True)
    out = ROOT / "v5/reports/published_comparators"
    out.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(results)
    result.to_csv(out / "mirfe_practitioner_predictions.csv", index=False)
    error = result.rating - result.prediction
    summary = {"n_practitioners": len(result), "MAE": float(abs(error).mean()),
               "RMSE": float(np.sqrt(np.mean(error ** 2))),
               "Pearson": float(result.rating.corr(result.prediction)),
               "Spearman": float(result.rating.rank().corr(result.prediction.rank())),
               "protocol": "grouped_inner_practitioner_LOSO_outer",
               "exact_published_reproduction": False}
    (out / "mirfe_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

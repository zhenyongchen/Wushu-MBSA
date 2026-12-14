"""Frozen, subject-grouped UI-PRMD secondary regression benchmark."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from mbsa.ui_prmd.anatomy import label as anatomy_label


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "mbsa/ui_prmd/results"
CFG = {"seed": 20261129, "inner_folds": 3, "ridge_alpha": [1.0, 10.0, 100.0],
       "outer": "leave_one_subject_out", "score_scale": "released_0_to_1"}


def measure(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    e = y - p
    return {"MAE": float(np.mean(abs(e))), "RMSE": float(np.sqrt(np.mean(e**2))),
            "R2": float(1 - np.sum(e**2) / np.sum((y-y.mean())**2)) if np.var(y) else np.nan,
            "Pearson": float(pearsonr(y, p).statistic) if len(y) > 2 and np.std(p) else np.nan,
            "Spearman": float(spearmanr(y, p).statistic) if len(y) > 2 and np.std(p) else np.nan}


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float):
    model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                          StandardScaler(), Ridge(alpha=alpha, solver="lsqr"))
    model.fit(x, y)
    return model


def main() -> None:
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "models").mkdir(exist_ok=True)
    (OUT / "frozen_config.json").write_text(json.dumps(CFG, indent=2) + "\n")
    manifest = pd.read_csv(OUT / "sample_manifest.csv")
    bank = pd.read_parquet(OUT / "feature_bank.parquet")
    assert manifest.sample_id.equals(bank.sample_id)
    assert manifest.subject.nunique() == 10 and len(manifest) == 1326
    exercise = pd.get_dummies(manifest.exercise, prefix="exercise", dtype=float).to_numpy()
    y = manifest.score.to_numpy(float)
    groups = manifest.subject.to_numpy(int)
    modes = {"Kinect-only": [c for c in bank if c.startswith("kinect_")],
             "Vicon-only": [c for c in bank if c.startswith("vicon_")],
             "Wushu-MBSA paired concatenation": [c for c in bank if c.startswith(("kinect_", "vicon_"))]}
    predictions = []
    configurations = []
    importance = []
    start = time.perf_counter()
    for held in sorted(set(groups)):
        train, test = np.flatnonzero(groups != held), np.flatnonzero(groups == held)
        assert set(groups[train]) == set(range(1, 11)) - {held}
        assert set(groups[test]) == {held}
        medians = {category: np.median(y[train][manifest.exercise.iloc[train].to_numpy() == category])
                   for category in range(1, 11)}
        for idx in test:
            predictions.append({"sample_id": manifest.sample_id.iloc[idx], "subject": held,
                                "exercise": int(manifest.exercise.iloc[idx]),
                                "condition": manifest.condition.iloc[idx], "actual": y[idx],
                                "prediction": float(medians[int(manifest.exercise.iloc[idx])]),
                                "model": "Exercise median"})
        for name, cols in modes.items():
            x = np.column_stack((exercise, bank[cols].to_numpy(float)))
            inner = GroupKFold(n_splits=CFG["inner_folds"])
            trial = []
            for alpha in CFG["ridge_alpha"]:
                fold_errors = []
                for tr_local, val_local in inner.split(x[train], y[train], groups[train]):
                    tr, val = train[tr_local], train[val_local]
                    assert not set(groups[tr]) & set(groups[val])
                    predictor = fit_ridge(x[tr], y[tr], alpha)
                    fold_errors.extend(abs(y[val] - predictor.predict(x[val])))
                trial.append(float(np.mean(fold_errors)))
            chosen = CFG["ridge_alpha"][int(np.argmin(trial))]
            predictor = fit_ridge(x[train], y[train], chosen)
            slug = {"Kinect-only": "kinect", "Vicon-only": "vicon",
                    "Wushu-MBSA paired concatenation": "paired"}[name]
            joblib.dump(predictor, OUT / "models" / f"subject_{held:02d}_{slug}_ridge.joblib", compress=3)
            p = np.clip(predictor.predict(x[test]), 0, 1)
            configurations.append({"held_out_subject": held, "model": name, "selected_alpha": chosen,
                                   "inner_MAE": min(trial), "training_subjects": ",".join(map(str, sorted(set(groups[train])))),
                                   "test_repetitions": len(test)})
            for idx, value in zip(test, p):
                predictions.append({"sample_id": manifest.sample_id.iloc[idx], "subject": held,
                                    "exercise": int(manifest.exercise.iloc[idx]),
                                    "condition": manifest.condition.iloc[idx], "actual": y[idx],
                                    "prediction": float(value), "model": name})
            if name == "Wushu-MBSA paired concatenation":
                coefs = predictor[-1].coef_
                for label, weight in zip([f"exercise_{i}" for i in range(1, 11)] + cols, coefs):
                    importance.append({"held_out_subject": held, "feature": label, "abs_standardized_coefficient": abs(float(weight))})
        print(f"Completed held-out subject {held}/10", flush=True)
    pred = pd.DataFrame(predictions)
    pred.to_csv(OUT / "individual_predictions.csv", index=False)
    pd.DataFrame(configurations).to_csv(OUT / "fold_configurations.csv", index=False)
    pd.DataFrame(importance).to_csv(OUT / "fold_feature_importance.csv", index=False)
    rows = []
    for model, frame in pred.groupby("model", sort=False):
        rows.append({"model": model, "samples": len(frame), "subjects": frame.subject.nunique(),
                     **measure(frame.actual.to_numpy(), frame.prediction.to_numpy())})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "table1_main_comparison.csv", index=False)
    table.to_csv(OUT / "table3_multimodal_contribution.csv", index=False)
    exercise_rows = []
    for (model, exercise_id), frame in pred.groupby(["model", "exercise"]):
        exercise_rows.append({"model": model, "exercise": exercise_id, "samples": len(frame),
                              "subjects": frame.subject.nunique(),
                              **measure(frame.actual.to_numpy(), frame.prediction.to_numpy())})
    pd.DataFrame(exercise_rows).to_csv(OUT / "table2_exercise_wise.csv", index=False)
    # Bootstrap whole participants. The statistic remains repetition-weighted.
    rng = np.random.default_rng(CFG["seed"])
    all_subjects = sorted(set(groups))
    draws = rng.choice(all_subjects, size=(10000, 10), replace=True)
    comparisons = []
    primary = pred[pred.model == "Wushu-MBSA paired concatenation"].set_index("sample_id").sort_index()
    for model in ["Exercise median", *modes]:
        frame = pred[pred.model == model].set_index("sample_id").sort_index()
        assert frame.index.equals(primary.index) and np.allclose(frame.actual, primary.actual)
        participant_errors = []
        boot_mae = []
        for sampled in draws:
            pieces = [frame[frame.subject == sub] for sub in sampled]
            merged = pd.concat(pieces)
            boot_mae.append(np.mean(abs(merged.actual - merged.prediction)))
        if model != "Wushu-MBSA paired concatenation":
            for sub in all_subjects:
                mask = primary.subject == sub
                participant_errors.append(np.mean(abs(primary.actual[mask]-primary.prediction[mask])) -
                                          np.mean(abs(frame.actual[mask]-frame.prediction[mask])))
            difference = np.asarray(participant_errors)
            boot_difference = difference[rng.integers(0, 10, size=(10000, 10))].mean(axis=1)
            comparisons.append({"comparator": model, "mean_participant_MAE_difference": difference.mean(),
                                "participant_bootstrap_95_low": np.quantile(boot_difference, .025),
                                "participant_bootstrap_95_high": np.quantile(boot_difference, .975),
                                "paired_subjects": 10, "Wilcoxon_two_sided_p": wilcoxon(difference).pvalue})
        table.loc[table.model == model, "participant_bootstrap_MAE_95_low"] = np.quantile(boot_mae, .025)
        table.loc[table.model == model, "participant_bootstrap_MAE_95_high"] = np.quantile(boot_mae, .975)
    table.to_csv(OUT / "table1_main_comparison.csv", index=False)
    table.to_csv(OUT / "table3_multimodal_contribution.csv", index=False)
    p_values = np.asarray([row["Wilcoxon_two_sided_p"] for row in comparisons])
    order = np.argsort(p_values)
    ranked = np.maximum.accumulate(p_values[order] * (len(p_values) - np.arange(len(p_values))))
    adjusted = np.empty_like(p_values)
    adjusted[order] = np.minimum(1, ranked)
    for row, value in zip(comparisons, adjusted):
        row["Holm_adjusted_p"] = value
    pd.DataFrame(comparisons).to_csv(OUT / "paired_statistics.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    ax.scatter(primary.actual, primary.prediction, s=9, alpha=.35)
    ax.plot([0, 1], [0, 1], color="black", linewidth=1)
    ax.set(xlabel="Released computational quality score", ylabel="Predicted score", xlim=(0, 1), ylim=(0, 1),
           title="UI-PRMD: held-out participants")
    fig.tight_layout(); fig.savefig(OUT / "figure1_actual_vs_predicted.png", dpi=300); fig.savefig(OUT / "figure1_actual_vs_predicted.pdf"); plt.close(fig)
    importance_frame = pd.DataFrame(importance)
    ranked = (importance_frame[importance_frame.feature.str.contains("group_", regex=False)]
              .groupby("feature").abs_standardized_coefficient.mean().nlargest(20).sort_values())
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.barh([anatomy_label(feature) for feature in ranked.index], ranked.values, color="#496b7a")
    ax.set(xlabel="Mean absolute standardized Ridge coefficient", title="UI-PRMD paired biomechanical descriptor importance")
    fig.tight_layout(); fig.savefig(OUT / "figure2_global_feature_importance.png", dpi=300); fig.savefig(OUT / "figure2_global_feature_importance.pdf"); plt.close(fig)
    (OUT / "runtime.json").write_text(json.dumps({"seconds": time.perf_counter()-start}, indent=2) + "\n")
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

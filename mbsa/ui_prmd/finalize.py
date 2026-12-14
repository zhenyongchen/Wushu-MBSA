"""Finish matched tables and subject-clustered inference after both runs finish."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from mbsa.ui_prmd.run_benchmark import measure


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "mbsa/ui_prmd/results"
SEED = 20261129


def main() -> None:
    basic = pd.read_csv(OUT / "individual_predictions.csv")
    pang_path = OUT / "pang_adaptation_predictions.csv"
    assert pang_path.exists(), "Pang adaptation still running"
    pang = pd.read_csv(pang_path)
    mirfe_path = OUT / "mirfe_adaptation_predictions.csv"
    assert mirfe_path.exists(), "MIRFE adaptation still running"
    mirfe = pd.read_csv(mirfe_path)
    data = pd.concat([basic, pang, mirfe], ignore_index=True)
    source = pd.read_csv(OUT / "sample_manifest.csv")
    models = list(data.model.unique())
    rng = np.random.default_rng(SEED)
    draws = rng.choice(np.arange(1, 11), size=(1000, 10), replace=True)
    overall, exercise, participant = [], [], []
    for name, frame in data.groupby("model", sort=False):
        assert len(frame) == len(source) and frame.sample_id.is_unique
        aligned = frame.merge(source[["sample_id", "subject", "exercise", "score"]], on="sample_id", validate="one_to_one")
        assert np.array_equal(aligned.subject_x, aligned.subject_y)
        assert np.allclose(aligned.actual, aligned.score)
        result = measure(frame.actual.to_numpy(), frame.prediction.to_numpy())
        row = {"model": name, "samples": len(frame), "subjects": frame.subject.nunique(), **result}
        blocks = {sub: frame[frame.subject == sub] for sub in range(1, 11)}
        replicated = {key: [] for key in result}
        for selection in draws:
            sample = pd.concat([blocks[sub] for sub in selection], ignore_index=True)
            values = measure(sample.actual.to_numpy(), sample.prediction.to_numpy())
            for key, value in values.items():
                replicated[key].append(value)
        for key, values in replicated.items():
            row[key + "_subject_bootstrap_95_low"] = float(np.nanquantile(values, .025))
            row[key + "_subject_bootstrap_95_high"] = float(np.nanquantile(values, .975))
        overall.append(row)
        for exercise_id, subset in frame.groupby("exercise"):
            exercise.append({"model": name, "exercise": exercise_id, "samples": len(subset),
                             "subjects": subset.subject.nunique(),
                             **measure(subset.actual.to_numpy(), subset.prediction.to_numpy())})
        for subject_id, subset in frame.groupby("subject"):
            participant.append({"model": name, "subject": subject_id, "samples": len(subset),
                                **measure(subset.actual.to_numpy(), subset.prediction.to_numpy())})
    summary = pd.DataFrame(overall)
    summary.to_csv(OUT / "table1_main_comparison.csv", index=False)
    summary[summary.model.isin(["Kinect-only", "Vicon-only", "Wushu-MBSA paired concatenation"])].to_csv(
        OUT / "table3_multimodal_contribution.csv", index=False)
    pd.DataFrame(exercise).to_csv(OUT / "table2_exercise_wise.csv", index=False)
    pd.DataFrame(participant).to_csv(OUT / "participant_results.csv", index=False)
    reference = data[data.model == "Wushu-MBSA paired concatenation"].set_index("sample_id").sort_index()
    comparisons = []
    for name in models:
        if name == "Wushu-MBSA paired concatenation":
            continue
        other = data[data.model == name].set_index("sample_id").sort_index()
        assert other.index.equals(reference.index)
        differences = []
        for subject in range(1, 11):
            mask = reference.subject == subject
            differences.append(float(np.mean(abs(reference.actual[mask]-reference.prediction[mask])) -
                                     np.mean(abs(other.actual[mask]-other.prediction[mask]))))
        difference = np.asarray(differences)
        boot = difference[rng.integers(0, 10, size=(10000, 10))].mean(axis=1)
        comparisons.append({"comparison": f"Paired MBSA minus {name}", "subjects": 10,
                            "mean_subject_MAE_difference": difference.mean(),
                            "bootstrap_95_low": np.quantile(boot, .025),
                            "bootstrap_95_high": np.quantile(boot, .975),
                            "Wilcoxon_two_sided_p": wilcoxon(difference).pvalue,
                            "MBSA_better_subjects": int(np.sum(difference < 0))})
    p = np.array([row["Wilcoxon_two_sided_p"] for row in comparisons])
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * (len(p)-np.arange(len(p)))))
    for row, value in zip(comparisons, adjusted):
        row["Holm_adjusted_p"] = value
    pd.DataFrame(comparisons).to_csv(OUT / "paired_statistics.csv", index=False)
    (OUT / "finalize_config.json").write_text(json.dumps({"seed": SEED, "bootstrap_subject_draws": 1000,
                                                            "paired_difference_bootstrap_draws": 10000,
                                                            "multiple_testing": "Holm across five paired comparisons"}, indent=2) + "\n")
    print(summary[["model", "MAE", "RMSE", "R2", "Pearson", "Spearman"]].to_string(index=False))


if __name__ == "__main__":
    main()

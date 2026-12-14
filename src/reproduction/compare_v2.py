"""Matched complete-cohort practitioner comparison and paired uncertainty."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .metrics import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["complete", "bafa"], default="complete")
    args = parser.parse_args()
    suffix = "_bafa" if args.cohort == "bafa" else ""
    cohort_name = "bafa1376_inferred" if suffix else "complete1815"
    out = Path("reports/reproduction")
    literature = pd.read_csv(out / f"subject_predictions{suffix}.csv")
    v2 = pd.read_csv(f"reports/v2_regularized_predictions{suffix}.csv")
    fusion = pd.read_csv(f"reports/v2_fusion_predictions{suffix}.csv")
    extra = []
    reference_variants = [("pang_lasso_dtw", "dtw_subject_predictions.csv"),
                          ("pang_training_adaptive", "training_ensemble_subject_predictions.csv")]
    if suffix:
        reference_variants += [
            ("pang_lasso_dtw_medoid", "dtw_subject_predictions_bafa_training_medoid.csv"),
            ("pang_lasso_dtw_global_leaky", "dtw_subject_predictions_bafa_global_highest.csv"),
            ("pang_nested_lasso_same_angles", "nested_lasso_subject_predictions_bafa.csv")]
    for model, path in reference_variants:
        if "_bafa_" not in path and not path.endswith("_bafa.csv"):
            path = path.replace(".csv", f"{suffix}.csv")
        if (out / path).exists():
            a = pd.read_csv(out / path)[["participant_id", "rating", "prediction"]].copy()
            a["model"] = model
            extra.append(a)
    old = literature.loc[literature.model.isin(["lasso", "linear", "decision_tree",
                                                "random_forest", "svr", "knn", "bagging"])].copy()
    old["model"] = "pang_uniform_" + old.model
    extra.append(old[["participant_id", "rating", "prediction", "model"]])
    if suffix and (out / "dtw_all_models_subject_predictions_bafa.csv").exists():
        aligned = pd.read_csv(out / "dtw_all_models_subject_predictions_bafa.csv")
        aligned = aligned.loc[aligned.model != "lasso"].copy()
        aligned["model"] = "pang_dtw_" + aligned.model
        extra.append(aligned[["participant_id", "rating", "prediction", "model"]])
    a = v2.loc[v2.cohort == ("bafa1376_inferred" if suffix else "all_filename_matched_1815")].copy()
    a["model"] = "v2_" + a.sensor + "_" + a.model
    extra.append(a[["participant_id", "rating", "prediction", "model"]])
    b = fusion.copy() if suffix else fusion.loc[
        fusion.model.isin(["concatenation", "learned_feature_reliability"])].copy()
    b["model"] = "v2_fusion_" + b.model
    extra.append(b[["participant_id", "rating", "prediction", "model"]])
    ids = sorted(literature.participant_id.unique())
    ratings = literature.drop_duplicates("participant_id").set_index("participant_id").rating
    for mode, value in [("B0_training_mean", np.mean), ("B1_training_median", np.median)]:
        extra.append(pd.DataFrame([{"participant_id": held, "rating": ratings[held],
                                    "prediction": float(value(ratings.drop(held))), "model": mode}
                                   for held in ids]))
    frame = pd.concat(extra, ignore_index=True)
    assert all(frame.groupby("model").participant_id.nunique() == 12)
    frame["absolute_error"] = abs(frame.rating-frame.prediction)
    frame.to_csv(out / f"matched_subject_predictions{suffix}.csv", index=False)
    rows = []
    for name, d in frame.groupby("model"):
        rows.append({"model": name, "unit": "practitioner", "cohort": cohort_name,
                     "aggregation": "mean_of_recordings_for_Pang; gesture_median_for_V2",
                     **evaluate(d.rating, d.prediction)})
    metrics = pd.DataFrame(rows).sort_values("MAE")
    metrics.to_csv(out / f"matched_v2_comparison{suffix}.csv", index=False)
    pivot = frame.pivot(index="participant_id", columns="model", values="absolute_error")
    baseline = "pang_uniform_lasso"
    rng = np.random.default_rng(2025)
    stats = []
    for name in pivot.columns:
        if name == baseline:
            continue
        diff = (pivot[name]-pivot[baseline]).to_numpy()
        draw = rng.integers(0, len(diff), size=(10000, len(diff)))
        means = diff[draw].mean(1)
        stats.append({"model": name, "reference": baseline, "mean_paired_error_difference": diff.mean(),
                      "median_paired_error_difference": np.median(diff),
                      "participants_benefiting": int((diff < 0).sum()),
                      "bootstrap_95_low": np.quantile(means, .025),
                      "bootstrap_95_high": np.quantile(means, .975),
                      "leave_one_practitioner_out_mean_min": min(np.delete(diff, i).mean() for i in range(len(diff))),
                      "leave_one_practitioner_out_mean_max": max(np.delete(diff, i).mean() for i in range(len(diff))),
                      "n_practitioners": len(diff), "exploratory": True})
    pd.DataFrame(stats).to_csv(out / f"statistical_analysis{suffix}.csv", index=False)
    published = pd.DataFrame([
        ("linear", .585, .789), ("decision_tree", .250, 1.043),
        ("random_forest", .548, .821), ("svr", .546, .847),
        ("knn", .566, .787), ("lasso", .290, .438),
        ("bagging", .527, .849), ("adaptive_ensemble", .290, .438),
    ], columns=["model", "published_aligned_MAE", "published_aligned_RMSE"])
    all_file = out / f"sample_loo_all_metrics{suffix}.csv"
    available_file = out / f"sample_loo_available_metrics{suffix}.csv"
    sample = pd.read_csv(all_file if all_file.exists() else
                         available_file if available_file.exists() else out / f"sample_loo_metrics{suffix}.csv")
    published["reproduced_sample_uniform_true_MAE"] = published.model.map(sample.set_index("model").MAE)
    published["reproduced_sample_uniform_MedAE"] = published.model.map(sample.set_index("model").MedAE)
    published["reproduced_sample_uniform_RMSE"] = published.model.map(sample.set_index("model").RMSE)
    dtw_available = out / f"sample_loo_available_metrics{suffix}_dtw.csv"
    dtw_sample_file = dtw_available if dtw_available.exists() else out / f"sample_dtw_lasso_metrics{suffix}.csv"
    if dtw_sample_file.exists():
        dtw_sample = pd.read_csv(dtw_sample_file).set_index("model")
        for metric in ("MAE", "MedAE", "RMSE"):
            published[f"reproduced_sample_global_DTW_{metric}"] = published.model.map(dtw_sample[metric])
    published["comparison_status"] = (
        "count-matched inferred Bafa cohort; reconstructed method; not exact"
        if suffix else "complete cohort differs from published Bafa; not exact")
    published.to_csv(out / f"published_vs_reproduced{suffix}.csv", index=False)
    available_predictions = out / f"sample_loo_available_predictions{suffix}.csv"
    overlapping = pd.read_csv(available_predictions if available_predictions.exists() else
                              out / f"sample_loo_predictions{suffix}.csv")
    gap_rows = []
    for model_name, d in overlapping.groupby("model"):
        agg = d.groupby("participant_id", as_index=False).agg(
            rating=("rating", "first"), prediction=("prediction", "mean"))
        subject_model = literature.loc[literature.model == model_name]
        gap_rows.append({
            "model": model_name, "cohort": cohort_name, "representation": "uniform32",
            "sample_LOO_recording_MAE": float(np.mean(abs(d.rating-d.prediction))),
            "sample_LOO_aggregated_practitioner_MAE": float(np.mean(abs(agg.rating-agg.prediction))),
            "subject_LOSO_practitioner_MAE": float(np.mean(abs(subject_model.rating-subject_model.prediction))),
            "different_evaluation_units": True,
            "same_practitioner_in_sample_training_fraction": float(d.same_practitioner_in_training.mean()),
        })
    gap = pd.DataFrame(gap_rows)
    if suffix and (out / "recording_group_loso_metrics_bafa.csv").exists():
        gap["source_clip_group_LOO_recording_MAE"] = np.where(
            gap.model == "lasso",
            pd.read_csv(out / "recording_group_loso_metrics_bafa.csv").MAE.iloc[0], np.nan)
    gap.to_csv(out / f"protocol_gap_analysis{suffix}.csv", index=False)
    if suffix:
        required = [
            ("B0", "B0_training_mean"), ("B1", "B1_training_median"),
            ("B2", "pang_uniform_lasso"), ("B3", "pang_lasso_dtw"),
            ("B4", "pang_training_adaptive"), ("B5", "v2_kinect_ridge"),
            ("B6", "v2_kinect_elastic_net"), ("B7", "v2_fusion_kinect"),
            ("B8", "v2_fusion_qualisys"), ("B9", "v2_fusion_concatenation"),
            ("B10", "v2_fusion_learned_feature_reliability"),
        ]
        mapped = pd.DataFrame(required, columns=["configuration_id", "model"])
        mapped = mapped.merge(metrics[["model", "MAE", "RMSE", "n"]], on="model", how="left")
        mapped["cohort"] = cohort_name
        mapped.to_csv(out / "required_model_ids_bafa.csv", index=False)
    print(metrics[["model", "MAE", "RMSE"]].to_string(index=False))


if __name__ == "__main__":
    main()

"""Assemble the requested named deliverables from completed, validated predictions.

This script never fits a model and never fills a missing experiment with estimates.
"""
from pathlib import Path
import pandas as pd

ROOT = Path("reports/reproduction")


def read(name):
    return pd.read_csv(ROOT / name)


def save(frame, name):
    frame.to_csv(ROOT / name, index=False)


def main():
    uniform = read("sample_loo_available_metrics_bafa.csv")
    dtw = read("sample_loo_available_metrics_bafa_dtw.csv")
    adaptive = read("published_style_adaptive_metrics_bafa.csv")
    adaptive_dtw = read("published_style_adaptive_metrics_bafa_dtw.csv")
    sample = pd.concat([uniform, dtw, adaptive, adaptive_dtw], ignore_index=True)
    save(sample, "sample_loo_metrics.csv")

    subject = read("subject_loso_metrics_bafa.csv")
    aligned = read("dtw_all_models_metrics_bafa.csv")
    ensemble = read("training_ensemble_metrics_bafa.csv")
    ensemble_dtw = read("training_ensemble_dtw_metrics_bafa.csv")
    if "representation" not in subject:
        subject.insert(2, "representation", "uniform32")
    if "representation" not in aligned:
        aligned.insert(2, "representation", "training_reference_dtw32")
    if "representation" not in ensemble:
        ensemble.insert(2, "representation", "uniform32")
    subject["model"] = "uniform_" + subject.model.astype(str)
    aligned["model"] = "dtw_" + aligned.model.astype(str)
    save(pd.concat([subject, aligned, ensemble, ensemble_dtw], ignore_index=True),
         "subject_loso_metrics.csv")

    individuals = [read("subject_predictions_bafa.csv"),
                   read("dtw_all_models_subject_predictions_bafa.csv"),
                   read("training_ensemble_subject_predictions_bafa.csv"),
                   read("training_ensemble_dtw_subject_predictions_bafa.csv")]
    individuals[0]["model"] = "uniform_" + individuals[0].model.astype(str)
    individuals[1]["model"] = "dtw_" + individuals[1].model.astype(str)
    for f in individuals:
        if "absolute_error" not in f:
            f["absolute_error"] = (f.rating - f.prediction).abs()
    combined = pd.concat(individuals, ignore_index=True)
    counts = combined.groupby("model").participant_id.nunique()
    if not counts.eq(12).all() or combined.duplicated(["model", "participant_id"]).any():
        raise ValueError("Expected exactly one prediction for each practitioner/model")
    save(combined, "subject_predictions.csv")

    gap = read("protocol_gap_analysis_bafa.csv")
    updated = []
    for model in uniform.model:
        one = uniform.loc[uniform.model == model].iloc[0]
        existing = gap.loc[gap.model == model]
        if not existing.empty:
            updated.append(existing.iloc[0].to_dict())
        else:
            p = read(f"sample_loo_{model}_predictions_bafa.csv")
            by_person = p.groupby("participant_id", as_index=False).agg(
                rating=("rating", "first"), prediction=("prediction", "mean"))
            strict = subject.loc[subject.model == "uniform_" + model].iloc[0]
            updated.append({"model": model, "cohort": "bafa1376_inferred",
                            "representation": "uniform32",
                            "sample_LOO_recording_MAE": one.MAE,
                            "sample_LOO_aggregated_practitioner_MAE":
                                (by_person.rating - by_person.prediction).abs().mean(),
                            "subject_LOSO_practitioner_MAE": strict.MAE,
                            "different_evaluation_units": True,
                            "same_practitioner_in_sample_training_fraction": 1.0,
                            "source_clip_group_LOO_recording_MAE": float("nan")})
    save(pd.DataFrame(updated), "protocol_gap_analysis.csv")

    matched = read("matched_v2_comparison_bafa.csv")
    if not set(["v2_kinect_elastic_net", "v2_kinect_ridge",
                "v2_fusion_concatenation", "v2_fusion_learned_feature_reliability",
                "B0_training_mean", "B1_training_median"]).issubset(set(matched.model)):
        raise ValueError("Missing required matched model")
    dtw_ensemble = ensemble_dtw.iloc[0].to_dict()
    dtw_ensemble.update({"model": "pang_training_adaptive_dtw", "unit": "practitioner",
                         "aggregation": "mean_of_recordings_for_Pang; gesture_median_for_V2"})
    matched = pd.concat([matched, pd.DataFrame([dtw_ensemble])], ignore_index=True)
    save(matched, "matched_v2_comparison.csv")
    matched_people = read("matched_subject_predictions_bafa.csv")
    dtw_people = read("training_ensemble_dtw_subject_predictions_bafa.csv")
    dtw_people["model"] = "pang_training_adaptive_dtw"
    save(pd.concat([matched_people, dtw_people], ignore_index=True),
         "matched_subject_predictions.csv")

    leak = read("reference_leakage_audit_bafa.csv")
    inner_refs = read("ensemble_dtw_inner_reference_manifest_bafa.csv")
    inner_refs = inner_refs.rename(columns={"outer_held_out": "held_out"})
    inner_refs["mode"] = "ensemble_inner_training_highest"
    inner_refs["held_out_reference_leakage"] = (
        (inner_refs.reference_practitioner == inner_refs.held_out) |
        (inner_refs.reference_practitioner == inner_refs.inner_validation))
    global_leak = read("global_reference_leakage_audit.csv")
    save(pd.concat([leak, inner_refs, global_leak], ignore_index=True),
         "reference_leakage_audit.csv")

    published = read("published_vs_reproduced_bafa.csv")
    for i, row in published.iterrows():
        model = row.model
        source = adaptive if model == "adaptive_ensemble" else uniform.loc[uniform.model == model]
        if len(source):
            source = source.iloc[0]
            for target, field in (("reproduced_sample_uniform_true_MAE", "MAE"),
                                  ("reproduced_sample_uniform_MedAE", "MedAE"),
                                  ("reproduced_sample_uniform_RMSE", "RMSE")):
                published.loc[i, target] = source[field]
        aligned_row = (adaptive_dtw if model == "adaptive_ensemble" else
                       dtw.loc[dtw.model == model])
        if len(aligned_row):
            aligned_row = aligned_row.iloc[0]
            for target, field in (("reproduced_sample_global_DTW_MAE", "MAE"),
                                  ("reproduced_sample_global_DTW_MedAE", "MedAE"),
                                  ("reproduced_sample_global_DTW_RMSE", "RMSE")):
                published.loc[i, target] = aligned_row[field]
    save(published, "published_vs_reproduced.csv")
    print("Saved named reproduction outputs; sample rows:", len(sample),
          "strict practitioner predictions:", len(combined),
          "published comparison rows:", len(published))


if __name__ == "__main__":
    main()

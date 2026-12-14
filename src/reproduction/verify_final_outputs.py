"""Fail closed on incomplete or mismatched final reproduction deliverables."""
import json
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    root = Path("reports/reproduction")
    required = ["LITERATURE_REPRODUCTION_REPORT.md", "published_vs_reproduced.csv",
                "sample_loo_metrics.csv", "subject_loso_metrics.csv",
                "subject_predictions.csv", "protocol_gap_analysis.csv",
                "matched_v2_comparison.csv", "reference_leakage_audit.csv",
                "implementation_deviations.csv", "test_results.txt"]
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise ValueError(f"Missing required outputs: {missing}")
    sample = pd.read_csv(root / "sample_loo_metrics.csv")
    people = pd.read_csv(root / "subject_predictions.csv")
    strict = pd.read_csv(root / "subject_loso_metrics.csv")
    published = pd.read_csv(root / "published_vs_reproduced.csv")
    if len(sample) != 16 or not sample.n.eq(1376).all():
        raise ValueError("Expected eight complete sample LOO methods for each representation")
    if len(strict) != 16 or not strict.n.eq(12).all():
        raise ValueError("Expected eight strict methods for each representation")
    if len(people) != 192 or people.duplicated(["model", "participant_id"]).any():
        raise ValueError("Expected exactly one prediction per method and practitioner")
    if not people.groupby("model").participant_id.nunique().eq(12).all():
        raise ValueError("A strict method is missing a practitioner")
    if len(published) != 8 or published[["reproduced_sample_uniform_true_MAE",
                                           "reproduced_sample_global_DTW_MAE"]].isna().any().any():
        raise ValueError("Incomplete published-versus-reproduced table")
    source = pd.read_parquet("data_processed/pang2025_feature_metadata.parquet")
    expected = set(source.loc[source.gesture_id.between(6, 13), "sample_id"])
    for name in ("sample_loo_random_forest_predictions_bafa_dtw.csv",
                 "sample_loo_bagging_predictions_bafa_dtw.csv"):
        f = pd.read_csv(root / name)
        if len(f) != 1376 or set(f.sample_id) != expected or not np.isfinite(f.prediction).all():
            raise ValueError(f"Incomplete or mismatched {name}")
    refs = pd.read_csv(root / "ensemble_dtw_inner_reference_manifest_bafa.csv")
    leaks = int(((refs.reference_practitioner == refs.outer_held_out) |
                 (refs.reference_practitioner == refs.inner_validation)).sum())
    if len(refs) != 1056 or leaks:
        raise ValueError("Inner DTW reference leakage or missing templates")
    result = {"required_files": len(required), "sample_metric_rows": len(sample),
              "strict_metric_rows": len(strict), "strict_prediction_rows": len(people),
              "published_comparison_rows": len(published),
              "dtw_tree_sample_ids": 1376, "inner_dtw_references": len(refs),
              "inner_dtw_reference_leaks": leaks, "status": "passed"}
    (root / "final_output_verification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

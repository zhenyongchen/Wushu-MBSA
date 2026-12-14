"""Static leakage checks and matched protocol diagnostics from saved runs."""
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    out = Path("reports/reproduction")
    meta = pd.read_parquet("data_processed/pang2025_feature_metadata.parquet")
    refs = pd.read_csv(out / "reference_manifest.csv")
    refs["held_out_reference_leakage"] = refs.held_out == refs.reference_practitioner
    assert len(refs) == 12*13 and not refs.held_out_reference_leakage.any()
    refs.to_csv(out / "reference_leakage_audit.csv", index=False)
    bafa_refs = []
    for tag in ("", "_training_medoid", "_global_highest"):
        path = out / f"reference_manifest_bafa{tag}.csv"
        if path.exists():
            r = pd.read_csv(path)
            r["held_out_reference_leakage"] = r.held_out == r.reference_practitioner
            bafa_refs.append(r)
    if bafa_refs:
        pd.concat(bafa_refs, ignore_index=True).to_csv(
            out / "reference_leakage_audit_bafa.csv", index=False)
    global_file = out / "sample_dtw_lasso_predictions_bafa.csv"
    if global_file.exists():
        global_pred = pd.read_csv(global_file)
        global_summary = pd.DataFrame([{
            "cohort": "bafa1376_inferred", "mode": "global_highest_rating_per_gesture",
            "recordings_evaluated": len(global_pred),
            "tests_whose_own_sample_is_template": int(global_pred.held_sample_is_reference.sum()),
            "tests_with_label_in_template_selection": int(global_pred.global_reference_selection_uses_held_label.sum()),
            "supports_unbiased_generalization": False,
        }])
        global_summary.to_csv(out / "global_reference_leakage_audit.csv", index=False)
    sample = pd.read_csv(out / "sample_loo_predictions.csv")
    assert sample.sample_id.is_unique and sample.same_practitioner_in_training.all()
    counts = meta.groupby("participant_id").size()
    session = meta.sample_id.str.extract(r"P\d{2}(T\d{2}C\d{2})")[0]
    diag = pd.DataFrame([{
        "cohort": "complete1815", "n_recordings": len(meta),
        "n_practitioners": meta.participant_id.nunique(),
        "min_recordings_per_practitioner": int(counts.min()),
        "max_recordings_per_practitioner": int(counts.max()),
        "sample_LOO_same_practitioner_training_fraction": float(sample.same_practitioner_in_training.mean()),
        "outer_reference_leakage_count": int(refs.held_out_reference_leakage.sum()),
        "session_code_available_fraction": float(session.notna().mean()),
        "session_code_interpretation": "T/C filename codes; independent session semantics unverified",
    }])
    diag.to_csv(out / "protocol_diagnostics.csv", index=False)
    print(diag.to_string(index=False))


if __name__ == "__main__":
    main()

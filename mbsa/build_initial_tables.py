"""Build verified dataset and V2-only publication tables; never insert old-cohort scores."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from baselines.metrics import icc2_1_absolute


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "mbsa" / "publication" / "tables"


def export(frame: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / f"{name}.csv", index=False)
    frame.to_excel(OUT / f"{name}.xlsx", index=False)
    (OUT / f"{name}.tex").write_text(frame.to_latex(index=False, escape=True, na_rep="—"), encoding="utf-8")


def main() -> None:
    cohort = pd.read_parquet(ROOT / "data_manifests/umons_pang2025_cohort.parquet")
    bank = pd.read_parquet(ROOT / "data_processed/umons_feature_bank_v2.parquet")
    cohort_ids = set(cohort.sample_id)
    selected = bank[bank.sample_id.isin(cohort_ids)]
    assert len(cohort) == len(selected) == 1376
    assert set(cohort.gesture_id) == set(range(6, 14))
    assert cohort.sample_id.is_unique and selected.sample_id.is_unique
    assert cohort.kinect_path.notna().all()
    # This historical manifest predates the full C3D download: its Qualisys
    # path field is empty. Check the actual archived filenames instead.
    with zipfile.ZipFile(ROOT / "data_raw/UMONS-TAICHI/Segmented_C3D.zip") as archive:
        q_names = set(archive.namelist())
    q_available = sum(f"Segmented_C3D/{sid}.c3d" in q_names for sid in cohort.sample_id)
    assert q_available == 1376
    q_columns = [name for name in selected if name.startswith("q__")]
    assert selected[q_columns].notna().any(axis=1).all()
    rows = [
        ("dataset", "UMONS-TAICHI"),
        ("cohort", "Inferred Bafa G06–G13; published individual membership unavailable"),
        ("recordings", len(cohort)),
        ("independently rated practitioners", cohort.participant_id.nunique()),
        ("gesture categories in cohort", cohort.gesture_id.nunique()),
        ("expertise rating scale", "0–10 per practitioner"),
        ("evaluation", "Outer practitioner LOSO; 11-practitioner inner LOSO for Ridge alpha"),
        ("Kinect filename-matched recordings", int(cohort.kinect_path.notna().sum())),
        ("Qualisys filename-matched recordings in downloaded C3D ZIP", q_available),
        ("Kinect median sampling rate (Hz)", round(float(np.median(cohort.fps_k)), 3)),
        ("Qualisys sampling rate (Hz)", 179),
        ("Pairing qualification", "Filename matched; not proven frame-synchronized"),
    ]
    rows.extend((f"gesture G{g:02d} recordings", int(n)) for g, n in cohort.gesture_id.value_counts().sort_index().items())
    export(pd.DataFrame(rows, columns=["characteristic", "value"]), "table1_dataset_characteristics")

    pred = pd.read_csv(ROOT / "reports/v2_fusion_predictions_bafa.csv")
    ours = pred[pred.model == "concatenation"].sort_values("participant_id")
    y = ours.rating.to_numpy(float)
    p = ours.prediction.to_numpy(float)
    err = y - p
    row = {"method": "Wushu-MBSA (V2 feature concatenation)", "cohort": "inferred_Bafa_1376",
           "input": "Kinect+Qualisys", "practitioners": len(ours),
           "MAE": np.mean(abs(err)), "RMSE": np.sqrt(np.mean(err**2)),
           "MSE": np.mean(err**2), "R2": 1 - np.sum(err**2)/np.sum((y-y.mean())**2),
           "Pearson": stats.pearsonr(y, p).statistic,
           "Spearman": stats.spearmanr(y, p).statistic,
           "sMAPE_percent": np.mean(200*abs(err)/(abs(y)+abs(p)+1e-8)),
           "ICC2_1_absolute": icc2_1_absolute(y, p),
           "status": "verified_existing_exploratory_result"}
    assert abs(row["MAE"] - 0.6078966448784795) < 1e-12
    export(pd.DataFrame([row]), "table2_verified_rows_only")
    export(ours[["participant_id", "rating", "prediction", "absolute_error", "selected_alpha"]],
           "table_s3_v2_practitioner_predictions")
    modality = pred.groupby("model", as_index=False).apply(
        lambda group: pd.Series({"MAE": np.mean(group.absolute_error),
                                 "RMSE": np.sqrt(np.mean((group.rating-group.prediction)**2))}),
        include_groups=False)
    export(modality, "table_s4_v2_modalities")
    (OUT / "source_audit.json").write_text(json.dumps({"cohort_manifest": "data_manifests/umons_pang2025_cohort.parquet",
        "V2_predictions": "reports/v2_fusion_predictions_bafa.csv",
        "V2_configuration": "configs/v2_feature_fusion.yaml",
        "note": "Table 2 contains only the verified V2 row; five full-Kinect comparator scores remain excluded."}, indent=2) + "\n")
    print(f"Wrote Table 1, verified Table 2 row, S3, S4 to {OUT}")


if __name__ == "__main__":
    main()

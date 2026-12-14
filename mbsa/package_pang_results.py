"""Copy audited Pang results into the MBSA folder without changing originals."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "mbsa/results/common_cohort/pang"
SOURCES = {
    "bafa/practitioner_predictions.csv": "reports/reproduction/training_ensemble_subject_predictions_bafa.csv",
    "bafa/recording_predictions.csv": "reports/reproduction/training_ensemble_recording_predictions_bafa.csv",
    "bafa/metrics.csv": "reports/reproduction/training_ensemble_metrics_bafa.csv",
    "bafa/ensemble_weights.csv": "reports/reproduction/ensemble_weights_bafa.csv",
    "bafa/runtime.txt": "reports/reproduction/ensemble_runtime_bafa.txt",
    "historical_full_kinect/practitioner_predictions.csv": "reports/reproduction/training_ensemble_subject_predictions.csv",
    "historical_full_kinect/metrics.csv": "reports/reproduction/training_ensemble_metrics.csv",
    "historical_v5_grouped_inner/practitioner_predictions.csv": "v5/reports/published_comparators/pang_grouped/practitioner_predictions.csv",
    "historical_v5_grouped_inner/ensemble_weights.csv": "v5/reports/published_comparators/pang_grouped/ensemble_weights.csv",
    "provenance/LITERATURE_REPRODUCTION_REPORT.md": "reports/reproduction/LITERATURE_REPRODUCTION_REPORT.md",
    "provenance/published_method_audit.md": "reports/reproduction/published_method_audit.md",
    "provenance/cohort_manifest.parquet": "data_manifests/umons_pang2025_cohort.parquet",
    "implementation/run_training_ensemble.py": "src/reproduction/run_training_ensemble.py",
    "implementation/pang2025_models.py": "src/reproduction/pang2025_models.py",
    "implementation/pang2025_ensemble.py": "src/reproduction/pang2025_ensemble.py",
    "implementation/pang2025_features.py": "src/reproduction/pang2025_features.py",
    "implementation/pang2025_alignment.py": "src/reproduction/pang2025_alignment.py",
    "implementation/baseline_pang_grouped.py": "v5/src/baseline_pang_grouped.py",
    "implementation/strict_loso.yaml": "configs/reproduction/strict_loso.yaml",
}


def metrics(path: Path) -> dict[str, float]:
    frame = pd.read_csv(path)
    assert len(frame) == 12
    key = "held_out" if "held_out" in frame else "participant_id"
    assert frame[key].is_unique
    assert set(frame[key]) == {f"P{i:02d}" for i in range(1, 13)}
    err = frame.rating.to_numpy(float) - frame.prediction.to_numpy(float)
    return {"MAE": float(np.mean(abs(err))), "RMSE": float(np.sqrt(np.mean(err**2)))}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    entries = []
    for dest, source in SOURCES.items():
        original = ROOT / source
        target = OUT / dest
        assert original.is_file(), original
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        assert digest == hashlib.sha256(original.read_bytes()).hexdigest()
        entries.append({"copy": dest, "source": source, "sha256": digest, "bytes": target.stat().st_size})
    bafa = metrics(OUT / "bafa/practitioner_predictions.csv")
    full = metrics(OUT / "historical_full_kinect/practitioner_predictions.csv")
    grouped = metrics(OUT / "historical_v5_grouped_inner/practitioner_predictions.csv")
    assert np.isclose(bafa["MAE"], .8592565341041789)
    assert np.isclose(full["MAE"], .9347401378619077, atol=1e-5)
    assert np.isclose(grouped["MAE"], .8568533868657843)
    rows = pd.read_csv(OUT / "bafa/recording_predictions.csv")
    assert len(rows) == 1376 and rows.sample_id.is_unique
    cohort = pd.read_parquet(OUT / "provenance/cohort_manifest.parquet")
    assert set(rows.sample_id) == set(cohort.sample_id)
    saved = pd.read_csv(OUT / "bafa/metrics.csv").iloc[0]
    assert np.isclose(bafa["MAE"], saved.MAE) and np.isclose(bafa["RMSE"], saved.RMSE)
    (OUT / "source_hashes.json").write_text(json.dumps({"files": entries}, indent=2) + "\n")
    (OUT / "README.md").write_text(
        "# Pang et al. adaptation: copied evidence\n\n"
        "The **Bafa** files are the Pang result used in Wushu-MBSA Table 2: "
        f"12 practitioner predictions, 1,376 recording predictions, MAE {bafa['MAE']:.6f}, "
        f"RMSE {bafa['RMSE']:.6f}. Weights are fitted using training practitioners only.\n\n"
        "`historical_full_kinect/` preserves the earlier full-cohort nested result "
        f"(MAE {full['MAE']:.6f}); `historical_v5_grouped_inner/` preserves the "
        f"different V5 full-Kinect run (MAE {grouped['MAE']:.6f}). Neither full-cohort "
        "score is substituted for the Bafa comparison.\n\n"
        "The method is an adaptation, not an exact paper reproduction. See "
        "`provenance/LITERATURE_REPRODUCTION_REPORT.md` for cohort, alignment, "
        "metric and released-code deviations. `source_hashes.json` verifies each "
        "copy against its unchanged original.\n", encoding="utf-8")
    print(f"Copied and verified {len(entries)} Pang files; Bafa {bafa}, full {full}, V5 {grouped}")


if __name__ == "__main__":
    main()

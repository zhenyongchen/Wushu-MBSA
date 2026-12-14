"""Create a verified, self-contained results export without raw datasets."""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "exports" / f"Wushu_MBSA_V2_consolidated_{date.today().isoformat()}"
ARCHIVE = DEST.with_suffix(".zip")


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(4 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def verify_source() -> dict:
    table = pd.read_csv(ROOT / "mbsa/publication/tables/table2_main_comparison.csv")
    assert len(table) == 6 and set(table.n_independent_practitioners) == {12}
    primary = table[table.model == "Wushu-MBSA (V2 concatenation)"].iloc[0]
    assert np.isclose(primary.MAE, .6078966448784796, atol=1e-12)
    assert np.isclose(primary.RMSE, .7221132599967167, atol=1e-12)
    pairwise = pd.read_csv(ROOT / "mbsa/publication/tables/table8_paired_uncertainty.csv")
    assert len(pairwise) == 5 and set(pairwise.paired_practitioners) == {12}
    robust = pd.read_csv(ROOT / "mbsa/results/robustness/practitioner_predictions.csv")
    metrics = pd.read_csv(ROOT / "mbsa/results/robustness/condition_metrics.csv")
    published = pd.read_csv(ROOT / "mbsa/publication/tables/table4_raw_motion_robustness.csv")
    assert len(robust) == 360 and len(metrics) == len(published) == 30
    assert robust.groupby(["condition", "model"]).held_out.nunique().eq(12).all()
    for (condition, model), rows in robust.groupby(["condition", "model"]):
        e = rows.rating.to_numpy(float) - rows.prediction.to_numpy(float)
        for source in (metrics, published):
            saved = source[(source.condition == condition) & (source.model == model)]
            assert len(saved) == 1
            assert np.isclose(saved.MAE.iloc[0], np.mean(abs(e)), atol=1e-11)
            assert np.isclose(saved.RMSE.iloc[0], np.sqrt(np.mean(e**2)), atol=1e-11)
    assert np.isclose(metrics[(metrics.condition == "coordinate_noise_10mm") &
                              (metrics.model == "concatenation")].MAE.iloc[0], 7.453333333333332)
    publication = ROOT / "mbsa/publication"
    for index in range(1, 9):
        assert list((publication / "tables").glob(f"table{index}_*.csv")), index
    for index in range(1, 10):
        assert list((publication / "figures").glob(f"figure{index}_*.pdf")), index
    assert len(list((publication / "figures").glob("supplement_s*_*.pdf"))) == 4
    ui = pd.read_csv(ROOT / "mbsa/ui_prmd/results/table1_main_comparison.csv")
    assert len(ui) == 6 and set(ui.subjects) == {10}
    return {"primary_V2_MAE": float(primary.MAE), "primary_V2_RMSE": float(primary.RMSE),
            "matched_models": len(table), "paired_statistical_tests": len(pairwise),
            "all_30_robustness_metrics_recomputed_from_individual_predictions": True,
            "published_table4_matches_saved_robustness_metrics": True,
            "coordinate_noise_10mm_V2_MAE": 7.453333333333332,
            "robustness_conditions": metrics.condition.nunique(),
            "robustness_models": metrics.model.nunique(),
            "robustness_practitioner_predictions": len(robust),
            "UI_PRMD_secondary_models": len(ui),
            "publication_table_files": len(list((publication / "tables").glob("*.*"))),
            "publication_figure_files": len(list((publication / "figures").glob("*.*")))}


def main() -> None:
    summary = verify_source()
    DEST.mkdir(parents=True, exist_ok=True)
    copied = []
    for path in (ROOT / "mbsa").rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts or path.name == "results.zip":
            continue
        relative = path.relative_to(ROOT)
        target = DEST / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        copied.append((path, target))
    extras = [ROOT / "configs/v2_feature_fusion.yaml", ROOT / "configs/v2_regularized.yaml",
              ROOT / "data_processed/umons_feature_bank_v2.parquet",
              ROOT / "data_manifests/umons_pang2025_cohort.parquet",
              ROOT / "src/train_v2_fusion.py", ROOT / "src/reliability/feature_gate.py",
              ROOT / "src/features/biomechanics.py", ROOT / "scripts/download_ui_prmd.py"]
    extras.extend((ROOT / "reports").glob("v2_*"))
    for path in extras:
        if not path.is_file():
            continue
        target = DEST / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        copied.append((path, target))
    manifest = []
    for source, target in copied:
        original, duplicate = sha256(source), sha256(target)
        assert original == duplicate, target
        manifest.append({"path": target.relative_to(DEST).as_posix(),
                         "bytes": target.stat().st_size, "sha256": duplicate})
    (DEST / "EXPORT_README.md").write_text(
        "# Wushu-MBSA V2 consolidated results export\n\n"
        "Primary Bafa results, matched literature adaptations, statistical comparisons, "
        "raw-motion robustness evidence, all publication tables and figures, checkpoints, "
        "source code and the UI-PRMD secondary benchmark are included. Raw licensed "
        "datasets are referenced by manifests but are not duplicated.\n\n"
        "Start with `mbsa/PROGRESS_REPORT.md`, `mbsa/SCIENTIFIC_DECISION.md`, "
        "and `mbsa/ui_prmd/SECONDARY_VALIDATION_REPORT.md`. "
        "`EXPORT_VALIDATION.json` records recomputed source checks. "
        "`SHA256_MANIFEST.json` hashes every copied source artifact.\n\n"
        "The V2 comparisons are exploratory; Holm-adjusted paired tests do not establish "
        "superiority. The 10 mm raw-coordinate-noise failure (MAE 7.453) remains included. "
        "UI-PRMD uses computational rehabilitation labels, with unverified score-generation "
        "subject isolation. No publication-readiness claim is made.\n", encoding="utf-8")
    (DEST / "EXPORT_VALIDATION.json").write_text(json.dumps(summary, indent=2) + "\n")
    (DEST / "SHA256_MANIFEST.json").write_text(json.dumps({"files": manifest}, indent=2) + "\n")
    with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6,
                         allowZip64=True) as zipout:
        for path in DEST.rglob("*"):
            if path.is_file():
                zipout.write(path, path.relative_to(DEST.parent))
    with zipfile.ZipFile(ARCHIVE) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(manifest) + 3
    print(json.dumps({"folder": str(DEST), "zip": str(ARCHIVE),
                      "copied_files": len(manifest), "zip_bytes": ARCHIVE.stat().st_size,
                      **summary}, indent=2))


if __name__ == "__main__":
    main()

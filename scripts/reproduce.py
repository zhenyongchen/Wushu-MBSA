"""Stepwise, resume-safe reproduction of V2 and UI-PRMD results.

Run from any directory with the intended Python environment. Completed training
stages are skipped; dependent summary tables refresh after new training outputs.
Use a fresh checkout for an independent rerun.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


@dataclass(frozen=True)
class Stage:
    name: str
    track: str
    command: tuple[str, ...]
    outputs: tuple[str, ...]


def py(*args: str) -> tuple[str, ...]:
    return (PYTHON, *args)


STAGES = (
    Stage("umons_c3d", "umons", py("download_c3d_parallel.py"),
          ("data_raw/UMONS-TAICHI/Segmented_C3D.zip",)),
    Stage("umons_download", "umons", py("download_umons.py"),
          ("data_raw/UMONS-TAICHI/Labels.zip", "data_raw/UMONS-TAICHI/Segmented_Kinect.zip",
           "data_raw/UMONS-TAICHI/download_verification.json")),
    Stage("umons_checksums", "umons", py("scripts/verify_dataset_archives.py", "--dataset", "umons"), ()),
    Stage("umons_metadata", "umons", ("git", "clone", "--depth", "1",
          "https://github.com/numediart/UMONS-TAICHI.git", "external/UMONS-TAICHI"),
          ("external/UMONS-TAICHI/Metadata.txt",)),
    Stage("umons_manifest", "umons", py("audit_umons.py"),
          ("data_manifests/umons_sequences.parquet",)),
    Stage("umons_c3d_audit", "umons", py("-m", "src.data.audit_c3d"),
          ("data_manifests/umons_paired_sequences.parquet", "reports/c3d_audit.json")),
    Stage("umons_pair_audit", "umons", py("-m", "src.data.audit_pairs"),
          ("reports/sensor_alignment_audit.csv",)),
    Stage("umons_cohort", "umons", py("-m", "src.reproduction.reconstruct_cohort"),
          ("data_manifests/umons_pang2025_cohort.parquet",)),
    Stage("umons_feature_bank", "umons", py("-m", "src.features.build_bank"),
          ("data_processed/umons_feature_bank_v2.parquet", "reports/v2_feature_bank_audit.json")),
    Stage("umons_corruption_bank", "umons", py("-m", "src.reliability.corruption_bank"),
          ("data_processed/v2_corruption_bank.parquet",)),
    Stage("umons_train_v2", "umons", py("-m", "src.train_v2_fusion", "--cohort", "bafa"),
          ("reports/v2_fusion_predictions_bafa.csv", "reports/v2_fusion_metrics_bafa.csv")),
    Stage("umons_verify_v2", "umons", py("-m", "mbsa.verify_v2"),
          ("mbsa/verified_v2_result.json",)),
    Stage("umons_corrupt_raw", "umons", py("-m", "mbsa.build_corrupted_features"),
          ("mbsa/results/robustness/corrupted_feature_bank.parquet",)),
    Stage("umons_robustness", "umons", py("-m", "mbsa.evaluate_robustness"),
          ("mbsa/results/robustness/practitioner_predictions.csv",
           "mbsa/results/robustness/condition_metrics.csv")),
    Stage("umons_robustness_table", "umons", py("-m", "mbsa.build_robustness_outputs"),
          ("mbsa/publication/tables/table4_raw_motion_robustness.csv",
           "mbsa/publication/figures/figure7_raw_motion_robustness.pdf")),
    Stage("ui_download", "ui-prmd", py("scripts/download_ui_prmd.py"),
          ("data_raw/UI-PRMD/download_manifest.json",)),
    Stage("ui_checksums", "ui-prmd", py("scripts/verify_dataset_archives.py", "--dataset", "ui-prmd"), ()),
    Stage("ui_feature_bank", "ui-prmd", py("-m", "mbsa.ui_prmd.build_data"),
          ("mbsa/ui_prmd/results/sample_manifest.csv", "mbsa/ui_prmd/results/feature_bank.parquet")),
    Stage("ui_train_ridge", "ui-prmd", py("-m", "mbsa.ui_prmd.run_benchmark"),
          ("mbsa/ui_prmd/results/individual_predictions.csv",
           "mbsa/ui_prmd/results/fold_configurations.csv")),
    Stage("ui_train_pang", "ui-prmd", py("-m", "mbsa.ui_prmd.run_pang_adaptation"),
          ("mbsa/ui_prmd/results/pang_adaptation_predictions.csv",)),
    Stage("ui_save_pang_models", "ui-prmd", py("-m", "mbsa.ui_prmd.save_pang_models"),
          ("mbsa/ui_prmd/results/models/pang_adaptation/subject_10_bagging.joblib",)),
    Stage("ui_train_mirfe", "ui-prmd", py("-m", "mbsa.ui_prmd.run_mirfe_adaptation"),
          ("mbsa/ui_prmd/results/mirfe_adaptation_predictions.csv",)),
    Stage("ui_finalize", "ui-prmd", py("-m", "mbsa.ui_prmd.finalize"),
          ("mbsa/ui_prmd/results/table1_main_comparison.csv",
           "mbsa/ui_prmd/results/table2_exercise_wise.csv",
           "mbsa/ui_prmd/results/table3_multimodal_contribution.csv")),
    Stage("ui_tables", "ui-prmd", py("-m", "mbsa.ui_prmd.publish_tables"),
          ("mbsa/ui_prmd/results/table1_main_comparison.tex",)),
    Stage("ui_verify", "ui-prmd", py("-m", "mbsa.ui_prmd.verify"),
          ("mbsa/ui_prmd/results/verification_manifest.json",)),
)


def selected_stages(track: str, start: str | None, through: str | None,
                    single: str | None) -> list[Stage]:
    stages = [stage for stage in STAGES if track == "all" or stage.track == track]
    names = [stage.name for stage in stages]
    if single:
        if single not in names:
            raise ValueError(f"Unknown stage {single!r} for track {track}")
        return [stages[names.index(single)]]
    first = names.index(start) if start else 0
    last = names.index(through) + 1 if through else len(stages)
    if first >= last:
        raise ValueError("--from must precede --through")
    return stages[first:last]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=["umons", "ui-prmd", "all"], default="all")
    parser.add_argument("--from", dest="start")
    parser.add_argument("--through")
    parser.add_argument("--stage", help="run one named stage; its prerequisites must already exist")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    stages = selected_stages(args.track, args.start, args.through, args.stage)
    if args.list:
        for stage in stages:
            print(f"{stage.track:7} {stage.name:26} {' '.join(stage.command)}")
        return
    log_dir = ROOT / "runs" / ("reproduction_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    records = []
    rebuilt: set[str] = set()
    for stage in stages:
        existing = [path for item in stage.outputs if (path := ROOT / item).is_file()]
        action = ("verify" if stage.name.endswith("checksums") or stage.name.endswith("verify_v2")
                  or stage.name == "ui_verify" else "skip_existing" if existing else "run")
        if stage.name == "ui_finalize" and rebuilt & {"ui_train_ridge", "ui_train_pang", "ui_train_mirfe"}:
            action = "refresh"
        if stage.name == "ui_tables" and "ui_finalize" in rebuilt:
            action = "refresh"
        if stage.name == "umons_robustness_table" and "umons_robustness" in rebuilt:
            action = "refresh"
        if existing and len(existing) != len(stage.outputs) and action != "refresh":
            raise RuntimeError(f"Partial stage {stage.name}: {len(existing)}/{len(stage.outputs)} outputs exist; inspect before rerunning")
        if args.dry_run:
            print(f"{stage.name}: {action} {' '.join(stage.command)}")
            continue
        print(f"[{stage.name}] {action}", flush=True)
        if action != "skip_existing":
            subprocess.run(stage.command, cwd=ROOT, check=True)
        if action in {"run", "refresh"}:
            rebuilt.add(stage.name)
        missing = [item for item in stage.outputs if not (ROOT / item).is_file()]
        if missing:
            raise RuntimeError(f"{stage.name} did not create {missing}")
        records.append({"stage": stage.name, "track": stage.track, "status": action,
                        "outputs": list(stage.outputs)})
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "stage_status.json").write_text(json.dumps(records, indent=2) + "\n")
    if not args.dry_run:
        print(f"Completed {len(records)} stages; log: {log_dir / 'stage_status.json'}")


if __name__ == "__main__":
    main()

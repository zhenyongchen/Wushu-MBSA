"""Hash MBSA source, configuration, predictions, tables and figures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INCLUDE = [ROOT / "mbsa", ROOT / "configs/v2_feature_fusion.yaml",
           ROOT / "src/train_v2_fusion.py", ROOT / "src/reliability/feature_gate.py",
           ROOT / "src/features/biomechanics.py",
           ROOT / "reports/v2_fusion_predictions_bafa.csv",
           ROOT / "reports/v2_fusion_metrics_bafa.csv",
           ROOT / "reports/reproduction/training_ensemble_subject_predictions_bafa.csv",
           ROOT / "data_manifests/umons_pang2025_cohort.parquet"]
OUT = ROOT / "mbsa/reproducibility_manifest.json"


def main() -> None:
    paths = []
    for item in INCLUDE:
        paths.extend(item.rglob("*") if item.is_dir() else [item])
    rows = []
    for path in sorted(set(paths)):
        if not path.is_file() or path == OUT or "__pycache__" in path.parts:
            continue
        rows.append({"path": path.relative_to(ROOT).as_posix(),
                     "bytes": path.stat().st_size,
                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    OUT.write_text(json.dumps({"files": rows}, indent=2) + "\n")
    print(len(rows), "files hashed")


if __name__ == "__main__":
    main()

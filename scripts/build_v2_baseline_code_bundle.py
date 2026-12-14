"""Export only V2 and related baseline source, without research-era V4/V5 trees."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "github_ready" / ("V2_and_related_baselines_code_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))


def copy(rel: str, target: str | None = None, replacements: dict[str, str] | None = None) -> None:
    source = ROOT / rel
    destination = OUT / (target or rel)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if replacements:
        content = source.read_text(encoding="utf-8")
        for old, new in sorted(replacements.items(), key=lambda item: -len(item[0])):
            content = content.replace(old, new)
        destination.write_text(content, encoding="utf-8")
    else:
        shutil.copy2(source, destination)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    for rel in ("requirements-v2.txt", "environment-pytorch.lock.txt", "download_umons.py",
                "download_c3d_parallel.py", "audit_umons.py", "configs/v2_feature_fusion.yaml",
                "configs/reproduction/strict_loso.yaml", "scripts/reproduce.py",
                "scripts/verify_dataset_archives.py", "scripts/download_ui_prmd.py",
                "scripts/export_mbsa_v2_latest.py"):
        copy(rel)
    for folder in ("src/data", "src/features", "src/reliability", "src/reproduction",
                   "mbsa/ui_prmd"):
        for path in (ROOT / folder).rglob("*.py"):
            if "__pycache__" not in path.parts:
                copy(path.relative_to(ROOT).as_posix())
    for rel in ("src/__init__.py", "src/train_v2_fusion.py", "src/train_v2_ablation.py",
                "mbsa/verify_v2.py", "mbsa/build_corrupted_features.py",
                "mbsa/build_robustness_outputs.py", "mbsa/build_verified_figures.py",
                "mbsa/build_initial_tables.py", "mbsa/build_common_cohort_table.py",
                "mbsa/evaluate_robustness.py", "mbsa/run_v2_ablation.py",
                "mbsa/run_matched_classical_adaptations.py", "mbsa/run_matched_core.py",
                "mbsa/package_pang_results.py", "mbsa/finalize_matched_comparison.py",
                "mbsa/build_partial_statistics.py", "mbsa/build_manifest.py"):
        replace = {
            "from v5.src.run_final_track_a import IDS, SEEDS, inner_group": "from baselines.protocol import IDS, SEEDS, inner_group",
            "from v5.src.run_final_track_a import IDS": "from baselines.protocol import IDS",
            "from v5.src.build_table2 import icc2_1_absolute": "from baselines.metrics import icc2_1_absolute",
            "from v4_1.src.phase1_motionbert_probe import aggregate as aggregate_embeddings": "from baselines.embedding import aggregate as aggregate_embeddings",
            "from v5.src.baseline_mirfe import": "from baselines.mirfe import",
            "from v5.src.baseline_motionagformer import": "from baselines.motionagformer import",
            "from v5.src.baseline_core import": "from baselines.core import",
            "from src.models.trust_wushu_r4.repetition_encoder import aggregate": "from baselines.repetition import aggregate",
        }
        content = (ROOT / rel).read_text(encoding="utf-8")
        copy(rel, replacements={old: new for old, new in replace.items() if old in content})
    copy("src/models/trust_wushu_r4/repetition_encoder.py", "baselines/repetition.py")
    copy("v5/src/baseline_mirfe.py", "baselines/mirfe.py", {
        "from src.models.trust_wushu_r4.repetition_encoder import aggregate": "from baselines.repetition import aggregate",
        "from v5.src.run_final_track_a import IDS, inner_group": "from baselines.protocol import IDS, inner_group",
        "Path(__file__).resolve().parents[2]": "Path(__file__).resolve().parents[1]",
    })
    copy("v5/src/baseline_motionagformer.py", "baselines/motionagformer.py", {
        "from v4_1.src.phase1_motionbert_probe import aggregate": "from baselines.embedding import aggregate",
        "from v5.src.run_final_track_a import IDS, inner_group": "from baselines.protocol import IDS, inner_group",
        "Path(__file__).resolve().parents[2]": "Path(__file__).resolve().parents[1]",
    })
    copy("v5/src/baseline_core.py", "baselines/core.py", {
        "from src.models.trust_wushu_r4.repetition_encoder import aggregate": "from baselines.repetition import aggregate",
        "from v5.src.run_final_track_a import IDS, inner_group": "from baselines.protocol import IDS, inner_group",
        "Path(__file__).resolve().parents[2]": "Path(__file__).resolve().parents[1]",
        'ROOT / "v5/external/CoRe"': 'ROOT / "external/CoRe"',
    })
    (OUT / "baselines/__init__.py").write_text("\"\"\"Published-method adaptations for V2 comparison.\"\"\"\n", encoding="utf-8")
    (OUT / "baselines/protocol.py").write_text(
        "IDS = [f'P{i:02d}' for i in range(1, 13)]\nSEEDS = (42, 123, 2026)\n\n"
        "def inner_group(index):\n    return [IDS[(index + offset) % 12] for offset in (1, 5, 9)]\n", encoding="utf-8")
    (OUT / "baselines/embedding.py").write_text(
        "import pandas as pd\n\ndef aggregate(reps, ids, gestures):\n"
        "    frame = pd.DataFrame(reps)\n    frame['participant_id'] = ids\n"
        "    frame['gesture_id'] = gestures\n"
        "    gesture = frame.groupby(['participant_id', 'gesture_id']).median(numeric_only=True)\n"
        "    return gesture.groupby('participant_id').mean()\n", encoding="utf-8")
    original = (ROOT / "v5/src/build_table2.py").read_text(encoding="utf-8")
    function = original[original.index("def icc2_1_absolute"):original.index("\ndef metrics")]
    (OUT / "baselines/metrics.py").write_text("import numpy as np\n\n" + function, encoding="utf-8")
    for rel in ("tests/test_biomechanics.py", "tests/test_reproduce_workflow.py",
                "tests/test_cohort_reconstruction.py", "mbsa/MODEL_AND_PROTOCOL.md",
                "mbsa/SCIENTIFIC_DECISION.md", "mbsa/REFERENCES.md"):
        copy(rel)
    shutil.copy2(ROOT / "scripts/build_v2_baseline_code_bundle.py", OUT / "scripts/build_v2_baseline_code_bundle.py")
    (OUT / "README.md").write_text(
        "# V2 multimodal feature concatenation and related baselines\n\n"
        "This source-only folder contains the fixed V2 UMONS pipeline, Pang reproduction, "
        "MIRFE, CoRe and MotionAGFormer adaptation code, and the UI-PRMD secondary validation code. "
        "It excludes the V4 and V5 research trees, generated results, datasets and checkpoints. "
        "The historical HFM comparator is excluded because it belongs to the V5 model code. "
        "The V2 result is MAE 0.608, RMSE 0.722 on the inferred Bafa cohort; this is an "
        "exploratory result, not a new evaluation.\n\n"
        "## Install and run\n\n"
        "Use Python 3.12, then `python -m pip install -r requirements-v2.txt`. "
        "For neural comparators, install PyTorch separately. From this folder run "
        "`python scripts/reproduce.py --track all --list` to see the ordered stages, "
        "then `python scripts/reproduce.py --track umons` and "
        "`python scripts/reproduce.py --track ui-prmd`. "
        "The runner downloads public archives, verifies hashes, audits data, trains V2 and "
        "UI-PRMD regressors, and tests saved predictions. It skips complete existing training stages.\n\n"
        "## Baseline commands and prerequisites\n\n"
        "`python -m src.reproduction.run_training_ensemble --cohort bafa` runs Pang. "
        "`python -m mbsa.run_matched_classical_adaptations --model mirfe` runs MIRFE. "
        "The MotionAGFormer branch needs the external pretrained representation cache; "
        "CoRe needs its external RegressTree implementation and CUDA. "
        "These external assets are not bundled, and their historical outputs cannot be "
        "recreated from this folder alone. See `mbsa/MODEL_AND_PROTOCOL.md` for cohort "
        "and comparability limits. The UI-PRMD score target is computed, not expert-rated Wushu.\n\n"
        "## Checks\n\n"
        "`python -m pytest -q tests/test_biomechanics.py mbsa/ui_prmd/test_ui_prmd.py "
        "tests/test_reproduce_workflow.py` runs data-independent tests. "
        "After data processing, run `python -m mbsa.verify_v2` and "
        "`python -m mbsa.ui_prmd.verify`. "
        "Dataset licenses apply to downloaded archives; this source bundle does not set "
        "a software license.\n", encoding="utf-8")
    files = sorted(path for path in OUT.rglob("*") if path.is_file())
    if any("v4_1" in path.relative_to(OUT).parts or "v5" in path.relative_to(OUT).parts for path in files):
        raise AssertionError("Research-era tree leaked into V2 bundle")
    manifest = [{"path": path.relative_to(OUT).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                for path in files]
    (OUT / "SOURCE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"folder": str(OUT), "files": len(files)}, indent=2))


if __name__ == "__main__":
    main()

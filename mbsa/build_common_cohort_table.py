"""Compile only completed, 12-practitioner common-cohort predictions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from mbsa.build_initial_tables import export
from baselines.metrics import icc2_1_absolute


ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "Wushu-MBSA (V2 concatenation)": ("reports/v2_fusion_predictions_bafa.csv", "Kinect+Qualisys"),
    "MIRFE (height-proxy adaptation)": ("mbsa/results/common_cohort/mirfe/practitioner_predictions.csv", "Kinect"),
    "CoRe (skeleton adaptation; 3-seed mean)": ("mbsa/results/common_cohort/core/practitioner_predictions.csv", "Kinect"),
    "MotionAGFormer (frozen adaptation)": ("mbsa/results/common_cohort/motion/practitioner_predictions.csv", "Kinect"),
    "Pang (training-only adaptive ensemble)": ("mbsa/results/common_cohort/pang/bafa/practitioner_predictions.csv", "Kinect"),
    "Wushu-RABiS-HFM (distilled; 3-seed mean)": ("mbsa/results/common_cohort/hfm/practitioner_predictions.csv", "Kinect"),
}


def main() -> None:
    rows = []
    for model, (relpath, modality) in SOURCES.items():
        path = ROOT / relpath
        if not path.exists():
            continue
        data = pd.read_csv(path)
        if model.startswith("Wushu-MBSA"):
            data = data[data.model == "concatenation"]
            id_col = "participant_id"
        elif model.startswith("Pang"):
            id_col = "participant_id"
        else:
            id_col = "held_out"
        if len(data) != 12 or data[id_col].nunique() != 12:
            continue
        data = data.sort_values(id_col)
        y, p = data.rating.to_numpy(float), data.prediction.to_numpy(float)
        e = y-p
        pretraining = ("full_Kinect_development_only_unlabeled_plus_distillation" if model.startswith("Wushu-RABiS-HFM")
                       else "external_H36M_pose_checkpoint" if model.startswith("MotionAGFormer")
                       else "none")
        rows.append({"model": model, "cohort": "inferred_Bafa_1376",
                     "input_modality": modality, "n_independent_practitioners": 12,
                     "extra_pretraining_scope": pretraining,
                     "MAE": np.mean(abs(e)), "RMSE": np.sqrt(np.mean(e**2)),
                     "MSE": np.mean(e**2),
                     "R2": 1-np.sum(e**2)/np.sum((y-y.mean())**2),
                     "Pearson": pearsonr(y,p).statistic,
                     "Spearman": spearmanr(y,p).statistic,
                     "sMAPE_percent": np.mean(200*abs(e)/(abs(y)+abs(p)+1e-8)),
                     "ICC2_1_absolute": icc2_1_absolute(y,p),
                     "prediction_source": relpath})
    result = pd.DataFrame(rows)
    assert len(result) >= 1
    export(result, "table2_common_cohort_partial")
    print(result[["model", "MAE", "RMSE", "input_modality"]].to_string(index=False))


if __name__ == "__main__":
    main()

"""Recheck the selected V2 result against saved practitioner predictions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs/v2_feature_fusion.yaml").read_text())
    assert cfg["outer_split"] == "leave_one_practitioner_out"
    assert cfg["inner_split"] == "leave_one_outer_training_practitioner_out"
    assert cfg["aggregation"] == "median_within_gesture_equal_gesture_slots"
    assert "concatenation" in cfg["methods"]
    data = pd.read_parquet(ROOT / cfg["feature_bank"])
    subset = data[data.gesture_id.between(6, 13)]
    assert len(data) == 1815 and len(subset) == 1376
    assert subset.participant_id.nunique() == 12
    assert set(subset.gesture_id.unique()) == set(range(6, 14))
    predictions = pd.read_csv(ROOT / "reports/v2_fusion_predictions_bafa.csv")
    selected = predictions[predictions.model == "concatenation"].sort_values("participant_id")
    assert len(selected) == 12 and selected.participant_id.is_unique
    assert set(selected.participant_id) == set(subset.participant_id)
    for row in selected.itertuples():
        training_ids = set(row.reliability_training_subjects.split(","))
        assert row.participant_id not in training_ids and len(training_ids) == 11
        assert row.n_comparable_features == 51
    error = selected.rating.to_numpy() - selected.prediction.to_numpy()
    metrics = {"MAE": float(np.mean(abs(error))), "RMSE": float(np.sqrt(np.mean(error**2)))}
    saved = pd.read_csv(ROOT / "reports/v2_fusion_metrics_bafa.csv").set_index("model").loc["concatenation"]
    assert all(np.isclose(metrics[key], saved[key], atol=1e-12) for key in metrics)
    out = ROOT / "mbsa/verified_v2_result.json"
    out.write_text(json.dumps({"cohort": "inferred_bafa_G06_G13", "recordings": 1376,
                               "practitioners": 12, "prediction_unit": "practitioner",
                               "exact_source_command": "python -m src.train_v2_fusion --cohort bafa",
                               "metrics": metrics}, indent=2) + "\n")
    print(out, metrics)


if __name__ == "__main__":
    main()

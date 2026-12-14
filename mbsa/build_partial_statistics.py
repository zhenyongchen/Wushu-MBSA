"""Exploratory paired comparisons for currently complete Bafa predictions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

from mbsa.build_initial_tables import export


ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "MIRFE height-proxy": "mbsa/results/common_cohort/mirfe/practitioner_predictions.csv",
    "CoRe skeleton adaptation": "mbsa/results/common_cohort/core/practitioner_predictions.csv",
    "MotionAGFormer frozen": "mbsa/results/common_cohort/motion/practitioner_predictions.csv",
    "Pang training-only ensemble": "mbsa/results/common_cohort/pang/bafa/practitioner_predictions.csv",
    "HFM distilled Bafa head": "mbsa/results/common_cohort/hfm/practitioner_predictions.csv",
}


def main() -> None:
    ours = pd.read_csv(ROOT / "reports/v2_fusion_predictions_bafa.csv")
    ours = ours[ours.model == "concatenation"].set_index("participant_id").sort_index()
    rng = np.random.default_rng(20261129)
    rows = []
    for name, rel in SOURCES.items():
        if not (ROOT / rel).exists():
            continue
        other = pd.read_csv(ROOT / rel)
        key = "participant_id" if "participant_id" in other else "held_out"
        other = other.set_index(key).sort_index()
        assert other.index.equals(ours.index) and np.allclose(other.rating, ours.rating)
        delta = abs(ours.rating - ours.prediction).to_numpy() - abs(other.rating - other.prediction).to_numpy()
        indices = rng.integers(0, 12, size=(20000, 12))
        boot = delta[indices].mean(axis=1)
        lo, hi = np.quantile(boot, [.025, .975])
        rows.append({"comparison": f"Wushu-MBSA minus {name}", "paired_practitioners": 12,
                     "MAE_difference": delta.mean(), "bootstrap_95_low": lo,
                     "bootstrap_95_high": hi, "Wilcoxon_two_sided_p": wilcoxon(delta).pvalue,
                     "MBSA_improved_practitioners": int((delta < 0).sum()),
                     "equal_errors": int((delta == 0).sum()), "status": "exploratory_partial_comparator_family"})
    adjusted = multipletests([r["Wilcoxon_two_sided_p"] for r in rows], method="holm")[1]
    for row, p in zip(rows, adjusted):
        row[f"Holm_p_among_{len(rows)}_available_comparators"] = p
    export(pd.DataFrame(rows), "table8_partial_paired_uncertainty")
    print(pd.DataFrame(rows)[["comparison", "MAE_difference", "bootstrap_95_low", "bootstrap_95_high"]].to_string(index=False))


if __name__ == "__main__":
    main()

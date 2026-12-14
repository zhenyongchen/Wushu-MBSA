"""Render anatomical labels from saved outer-fold coefficients."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mbsa.ui_prmd.anatomy import label


OUT = Path(__file__).resolve().parent / "results"


def main() -> None:
    data = pd.read_csv(OUT / "fold_feature_importance.csv")
    assert data.held_out_subject.nunique() == 10
    data = data[data.feature.str.contains("group_", regex=False)]
    ranked = data.groupby("feature").abs_standardized_coefficient.mean().nlargest(20).sort_values()
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh([label(feature) for feature in ranked.index], ranked.values, color="#496b7a")
    ax.set(xlabel="Mean absolute standardized Ridge coefficient",
           title="UI-PRMD paired biomechanical descriptor importance")
    fig.tight_layout()
    fig.savefig(OUT / "figure2_global_feature_importance.png", dpi=300)
    fig.savefig(OUT / "figure2_global_feature_importance.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()

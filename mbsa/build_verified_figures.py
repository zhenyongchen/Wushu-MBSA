"""Figures backed by completed MBSA observations only."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "mbsa/publication/figures"


def save(fig, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix, dpi in (("png", 600), ("tiff", 600), ("pdf", 300), ("svg", 300)):
        fig.savefig(OUT / f"{stem}.{suffix}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def actual_vs_predicted() -> None:
    frame = pd.read_csv(ROOT / "reports/v2_fusion_predictions_bafa.csv")
    frame = frame[frame.model == "concatenation"].sort_values("participant_id")
    assert len(frame) == 12
    y, p = frame.rating.to_numpy(), frame.prediction.to_numpy()
    mae = np.mean(abs(y-p))
    rmse = np.sqrt(np.mean((y-p)**2))
    r2 = 1 - np.sum((y-p)**2)/np.sum((y-y.mean())**2)
    fig, ax = plt.subplots(figsize=(6.4, 5.8), layout="constrained")
    ax.plot([0, 10], [0, 10], color="#545454", linestyle="--", linewidth=1.2, label="Perfect prediction")
    ax.scatter(y, p, s=70, c="#287e83", edgecolors="white", linewidths=.7, zorder=3)
    for row in frame.itertuples():
        ax.annotate(row.participant_id, (row.rating, row.prediction), xytext=(5, 5),
                    textcoords="offset points", fontsize=8)
    ax.set(xlim=(4.5, 10.1), ylim=(4.5, 10.1), xlabel="Expert rating (0–10)",
           ylabel="Held-practitioner prediction (0–10)",
           title="Wushu-MBSA: practitioner LOSO on inferred Bafa cohort")
    ax.text(.03, .97, f"n=12  |  MAE={mae:.3f}  |  RMSE={rmse:.3f}  |  R²={r2:.3f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", alpha=.85))
    ax.grid(alpha=.2)
    ax.legend(loc="lower right", frameon=False)
    save(fig, "figure5_actual_vs_predicted")


if __name__ == "__main__":
    actual_vs_predicted()

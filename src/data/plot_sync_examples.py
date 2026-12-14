"""Render three label-blind relative synchrony examples from original archives."""
from pathlib import Path
import zipfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from src.data.c3d import read_c3d_zip_member
from src.data.umons import parse_kinect
from .pair_verification import speed_signal


def main():
    out = Path("reports/multimodal/synchronization_examples")
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv("reports/multimodal/paired_recordings_candidates.csv")
    good = data.loc[data.algorithmic_pair_status == "high_evidence_relative_pair"]
    bad = data.loc[(data.algorithmic_pair_status == "rejected") &
                   (data.max_speed_correlation < .25) &
                   data.pelvis_speed_correlation_at_selected_lag.notna()]
    examples = [good.iloc[(good.max_speed_correlation - good.max_speed_correlation.median()).abs().argmin()],
                bad.iloc[(bad.max_speed_correlation - bad.max_speed_correlation.median()).abs().argmin()],
                good.iloc[(good.best_lag_s.abs() - .1).abs().argmin()]]
    labels = ["representative_high_evidence", "rejected_low_agreement", "lag_boundary"]
    with zipfile.ZipFile("data_raw/UMONS-TAICHI/Segmented_Kinect.zip") as kz, \
         zipfile.ZipFile("data_raw/UMONS-TAICHI/Segmented_C3D.zip") as qz:
        for label, row in zip(labels, examples):
            k = parse_kinect(kz.read(row.kinect_path))
            q = read_c3d_zip_member(qz, row.qualisys_path)
            fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
            for ax, anchor in zip(axes, ("pelvis", "wrist_l")):
                tk, sk = speed_signal(k, anchor)
                tq, sq = speed_signal(q, anchor, q_downsample=True)
                end = min(tk[-1], tq[-1], 20)
                grid = np.arange(0, end, 1 / 30)
                a = gaussian_filter1d(np.interp(grid, tk, sk), 2)
                b = gaussian_filter1d(np.interp(grid, tq, sq), 2)
                a = (a - np.mean(a)) / max(np.std(a), 1e-8)
                b = (b - np.mean(b)) / max(np.std(b), 1e-8)
                ax.plot(grid, a, label="Kinect", linewidth=1.3)
                ax.plot(grid - row.best_lag_s, b, label="Qualisys (relative lag applied)",
                        linewidth=1.3, alpha=.8)
                ax.set_ylabel(anchor + " speed (z)")
                ax.grid(alpha=.2)
            axes[0].legend(loc="upper right", fontsize=8)
            axes[1].set_xlabel("Segment-local time (s); original absolute offset unavailable")
            fig.suptitle(f"{row.sample_id} | {label} | main r={row.max_speed_correlation:.3f}, "
                         f"lag={row.best_lag_s:+.3f}s")
            fig.tight_layout()
            fig.savefig(out / f"{label}.png", dpi=180)
            plt.close(fig)
    print([str(out / f"{label}.png") for label in labels])


if __name__ == "__main__":
    main()

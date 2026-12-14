"""Plot speed-envelope evidence for selected candidate pairs."""
import argparse
from pathlib import Path
import zipfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from .c3d import read_c3d_zip_member
from .pairing import motion_energy
from .umons import parse_kinect


def plot_pair(row, kinect_archive, c3d_archive, output):
    with zipfile.ZipFile(kinect_archive) as kz, zipfile.ZipFile(c3d_archive) as qz:
        k = parse_kinect(kz.read(row.kinect_path))
        q = read_c3d_zip_member(qz, row.qualisys_path)
    tk, ek = motion_energy(k)
    tq, eq = motion_energy(q)
    fig, axis = plt.subplots(figsize=(9, 3.5))
    axis.plot(tk - tk[0], ek, label="Kinect median point speed", alpha=.8)
    axis.plot(tq - tq[0] + row.best_lag_s, eq, label="Qualisys median marker speed", alpha=.7)
    axis.set(xlabel="Seconds from segment start (Qualisys shifted by estimated lag)",
             ylabel="Median point speed (m/s)", title=f"Candidate {row.sample_id}")
    axis.legend()
    fig.tight_layout()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", default="reports/sensor_alignment_audit.csv")
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--kinect", default="data_raw/UMONS-TAICHI/Segmented_Kinect.zip")
    parser.add_argument("--c3d", default="data_raw/UMONS-TAICHI/Segmented_C3D.zip")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    audit = pd.read_csv(args.audit)
    rows = audit.loc[audit.sample_id == args.sample_id]
    if len(rows) != 1:
        raise ValueError("Expected one matching candidate")
    plot_pair(rows.iloc[0], args.kinect, args.c3d, args.output)


if __name__ == "__main__":
    main()

"""Static vector figures from saved practitioner-level predictions."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save(fig, path):
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["complete", "bafa"], default="complete")
    args = parser.parse_args()
    suffix = "_bafa" if args.cohort == "bafa" else ""
    out = Path("reports/reproduction/figures" + suffix)
    out.mkdir(exist_ok=True, parents=True)
    frame = pd.read_csv(f"reports/reproduction/matched_subject_predictions{suffix}.csv")
    selected = ["B0_training_mean", "pang_uniform_lasso", "pang_lasso_dtw",
                "pang_training_adaptive", "v2_kinect_elastic_net",
                "v2_fusion_concatenation", "v2_fusion_learned_feature_reliability"]
    subset = frame.loc[frame.model.isin(selected)]
    pivot = subset.pivot(index="participant_id", columns="model", values="absolute_error")[selected]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for j, name in enumerate(selected):
        values = pivot[name].to_numpy()
        ax.scatter(np.full(len(values), j), values, s=18, alpha=.42, color="#295b83")
        ax.plot([j-.24, j+.24], [values.mean()]*2, color="#bd4c34", lw=2)
    ax.set_xticks(range(len(selected)), [s.replace("_", " ") for s in selected], rotation=30, ha="right")
    ax.set_ylabel("Absolute error (expert rating points)")
    ax.set_title("Held-out practitioner errors (n=12; red bars are means)")
    ax.grid(axis="y", alpha=.25)
    save(fig, out / "practitioner_errors")

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    for name, marker, color in [("pang_uniform_lasso", "o", "#325f96"),
                                ("pang_lasso_dtw", "^", "#aa6537"),
                                ("v2_kinect_elastic_net", "s", "#38765c")]:
        d = subset.loc[subset.model == name]
        ax.scatter(d.rating, d.prediction, marker=marker, s=35, alpha=.85,
                   label=name.replace("_", " "), color=color)
    ax.plot([4, 10], [4, 10], "k--", lw=1)
    ax.set(xlim=(4, 10), ylim=(4, 10), xlabel="Expert mean rating", ylabel="Predicted rating",
           title="Practitioner-independent predictions")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    save(fig, out / "held_out_predictions")
    if suffix:
        gap = pd.read_csv("reports/reproduction/protocol_gap_analysis_bafa.csv")
        gap = gap.set_index("model").loc[["linear", "decision_tree", "svr", "knn", "lasso"]]
        fig, ax = plt.subplots(figsize=(7, 4))
        pos = np.arange(len(gap))
        ax.bar(pos-.18, gap.sample_LOO_recording_MAE, .35, label="Recording held out", color="#6c9fbd")
        ax.bar(pos+.18, gap.subject_LOSO_practitioner_MAE, .35,
               label="Practitioner held out", color="#be6747")
        ax.set_xticks(pos, gap.index)
        ax.set_ylabel("MAE (rating points; different evaluation units)")
        ax.set_title("Protocol sensitivity on 1,376 Bafa recordings")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=.2)
        save(fig, out / "protocol_gap")
    print(out)


if __name__ == "__main__":
    main()

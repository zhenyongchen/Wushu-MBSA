"""Training-background linear Lasso attributions, exploratory only."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .pang2025_models import make_model
from .pang2025_features import FEATURE_NAMES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["complete", "bafa"], default="complete")
    args = parser.parse_args()
    suffix = "_bafa" if args.cohort == "bafa" else ""
    out = Path("reports/reproduction")
    meta = pd.read_parquet("data_processed/pang2025_feature_metadata.parquet")
    uniform = np.load("data_processed/pang2025_uniform32_angles.npy").reshape(len(meta), -1)
    if suffix:
        selected = meta.gesture_id.between(6, 13).to_numpy()
        meta, uniform = meta.loc[selected].reset_index(drop=True), uniform[selected]
    y, groups = meta.rating.to_numpy(float), meta.participant_id.to_numpy()
    rows, fidelity = [], []
    for mode in ("uniform32", "dtw_training_reference"):
        for held in sorted(set(groups)):
            x = (uniform if mode == "uniform32" else
                 np.load(f"data_processed/pang2025_dtw_loso{suffix}/held_{held}.npy"))
            train, test = groups != held, groups == held
            model = make_model("lasso")
            model.fit(x[train], y[train])
            background = x[train].mean(axis=0)
            test_mean = x[test].mean(axis=0)
            contributions = model.coef_ * (test_mean-background)
            baseline = float(model.predict(background[None])[0])
            prediction = float(model.predict(x[test]).mean())
            fidelity.append({"mode": mode, "held_out": held, "prediction": prediction,
                             "baseline_prediction": baseline,
                             "sum_contributions": float(contributions.sum()),
                             "reconstruction_error": abs(prediction-baseline-contributions.sum()),
                             "nonzero_coefficients": int(np.count_nonzero(model.coef_))})
            for j, value in enumerate(contributions):
                rows.append({"mode": mode, "held_out": held, "sample_point": j//18,
                             "angle_name": FEATURE_NAMES[j%18], "contribution": float(value),
                             "coefficient": float(model.coef_[j])})
    frame = pd.DataFrame(rows)
    frame.to_csv(out / f"explanation_contributions{suffix}.csv", index=False)
    f = pd.DataFrame(fidelity)
    f.to_csv(out / f"explanation_fidelity{suffix}.csv", index=False)
    ranked = frame.groupby(["mode", "angle_name"]).contribution.apply(lambda v: np.mean(abs(v))).reset_index(name="mean_absolute_contribution")
    ranked.to_csv(out / f"explanation_global_angles{suffix}.csv", index=False)
    (out / f"explainability_report{suffix}.md").write_text(
        "# Exploratory Lasso explanations\n\n"
        "For each outer practitioner, fixed-alpha Lasso was refitted on the other 11. "
        "The training-fold feature mean is the explanation background. For a linear "
        "model, `coefficient * (held-person mean feature - training mean feature)` "
        "gives an interventional mean-background contribution. The saved local "
        "attributions sum to each practitioner's mean model prediction, with "
        f"maximum algebraic residual {f.reconstruction_error.max():.3g}. "
        "This is an exact algebraic fidelity check for the linear predictor, "
        "not evidence that the anatomical changes are causal or corrective. "
        "Correlated joint-angle features and arbitrary template choice can change "
        "individual attributions. No expert has validated a coaching suggestion.\n\n"
        "The current PyTorch environment has no `shap` package. These are "
        "linear mean-background attributions; model-agnostic Kernel SHAP and "
        "anatomically plausible perturbation fidelity remain incomplete.\n",
        encoding="utf8")
    print(f.groupby("mode").reconstruction_error.max())


if __name__ == "__main__":
    main()

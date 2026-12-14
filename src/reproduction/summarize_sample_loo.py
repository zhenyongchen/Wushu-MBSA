"""Summarize only fully completed sample-LOO model files."""
from pathlib import Path
import argparse
import pandas as pd
from .pang2025_models import MODEL_ORDER
from .metrics import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["complete", "bafa"], default="bafa")
    parser.add_argument("--representation", choices=["uniform", "global_dtw"], default="uniform")
    args = parser.parse_args()
    suffix = "_bafa" if args.cohort == "bafa" else ""
    rep_suffix = "_dtw" if args.representation == "global_dtw" else ""
    expected = 1376 if suffix else 1815
    out = Path("reports/reproduction")
    records = []
    for name in MODEL_ORDER:
        path = out / ((f"sample_dtw_lasso_predictions{suffix}.csv" if rep_suffix else
                       f"sample_loo_predictions{suffix}.csv") if name == "lasso" else
                      f"sample_loo_{name}_predictions{suffix}{rep_suffix}.csv")
        if path.exists():
            data = pd.read_csv(path)
            data["model"] = name
            if len(data) == expected and data.sample_id.is_unique:
                records.append(data)
    frame = pd.concat(records, ignore_index=True)
    frame.to_csv(out / f"sample_loo_available_predictions{suffix}{rep_suffix}.csv", index=False)
    metrics = []
    for name, d in frame.groupby("model"):
        metrics.append({"model": name, "cohort": "bafa1376_inferred" if suffix else "complete1815",
                        "representation": "global_reference_dtw32" if rep_suffix else "uniform32",
                        "unit": "recording",
                        **evaluate(d.rating, d.prediction)})
    result = pd.DataFrame(metrics)
    result.to_csv(out / f"sample_loo_available_metrics{suffix}{rep_suffix}.csv", index=False)
    print(result[["model", "n", "MAE", "MedAE", "RMSE"]].to_string(index=False))


if __name__ == "__main__":
    main()

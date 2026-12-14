"""Export completed UI-PRMD tables as publication-ready LaTeX."""

from pathlib import Path

import pandas as pd


OUT = Path(__file__).resolve().parent / "results"


def main() -> None:
    selected = {
        "table1_main_comparison": ["model", "samples", "subjects", "MAE", "RMSE", "R2", "Pearson", "Spearman",
                                   "MAE_subject_bootstrap_95_low", "MAE_subject_bootstrap_95_high"],
        "table2_exercise_wise": ["model", "exercise", "samples", "subjects", "MAE", "RMSE", "R2", "Pearson", "Spearman"],
        "table3_multimodal_contribution": ["model", "samples", "subjects", "MAE", "RMSE", "R2", "Pearson", "Spearman"],
    }
    for name, columns in selected.items():
        data = pd.read_csv(OUT / f"{name}.csv")[columns]
        (OUT / f"{name}.tex").write_text(data.to_latex(index=False, float_format="%.3f", escape=True), encoding="utf-8")


if __name__ == "__main__":
    main()

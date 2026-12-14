"""Finalize six-row Bafa Table 2 and five-comparison Table 8 after all folds."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from mbsa.build_initial_tables import export


ROOT=Path(__file__).resolve().parents[1]


def main():
    folder=ROOT/"mbsa/publication/tables"
    main=pd.read_csv(folder/"table2_common_cohort_partial.csv")
    stats=pd.read_csv(folder/"table8_partial_paired_uncertainty.csv")
    hfm=pd.read_csv(ROOT/"mbsa/results/common_cohort/hfm/practitioner_predictions_by_seed.csv")
    assert len(main)==6 and len(stats)==5
    assert len(hfm)==36 and not hfm.duplicated(["seed","held_out"]).any()
    assert set(hfm.seed)=={42,123,2026}
    assert set(main.cohort)=={"inferred_Bafa_1376"}
    assert (main.n_independent_practitioners==12).all()
    stats["status"]="exploratory_full_five_comparator_family"
    stats=stats.rename(columns={"Holm_p_among_5_available_comparators":"Holm_p_among_5_comparators"})
    export(main,"table2_main_comparison")
    export(stats,"table8_paired_uncertainty")
    scope={"comparison_unit":"12 held-out independently rated practitioners",
           "cohort":"inferred Bafa G06–G13, same 1,376 recording IDs at evaluation",
           "modality_difference":"MBSA Kinect+Qualisys; all five comparators Kinect only",
           "pretraining_difference":"MotionAGFormer external H36M pose checkpoint; HFM outer-excluded full-development Kinect unlabeled pretraining includes non-Bafa recordings",
           "model_selection":"Methods' training-only inner procedures differ; see MODEL_AND_PROTOCOL.md",
           "statistical_scope":"Exploratory after repeated inspection of same 12 outer practitioners; Holm correction across five comparator tests; no confirmatory superiority claim",
           "publication_scope":"Matched test cohort and practitioner unit, but not identical information or training budgets"}
    (folder/"table2_table8_scope.json").write_text(json.dumps(scope,indent=2)+"\n")
    print("Finalized six-row Table 2 and five-comparison Table 8 with scope note")


if __name__=="__main__":main()

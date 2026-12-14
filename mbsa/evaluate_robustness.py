"""Frozen clean-trained V2 models on deterministic raw-motion corruptions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mbsa.run_v2_ablation import normalized_features
from src.data.umons import ratings_from_metadata
from src.reliability.feature_gate import comparable_keys
from src.train_v2_fusion import aggregate_subjects, score
from baselines.protocol import IDS


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"mbsa/results/robustness"
METHODS=("concatenation","kinect","qualisys")


def main():
    clean=pd.read_parquet(ROOT/"data_processed/umons_feature_bank_v2.parquet")
    clean=clean[clean.gesture_id.between(6,13)].copy()
    damaged=pd.read_parquet(OUT/"corrupted_feature_bank.parquet")
    assert len(clean)==1376 and damaged.sample_id.nunique()==1376
    keys=comparable_keys(clean.columns)
    n=len(keys)
    saved=pd.read_csv(ROOT/"reports/v2_fusion_predictions_bafa.csv").set_index(["participant_id","model"])
    ratings=ratings_from_metadata(ROOT/"external/UMONS-TAICHI/Metadata.txt")
    y=np.array([ratings[s] for s in IDS])
    rows=[]
    conditions=["clean"]+sorted(damaged.condition.unique())
    for held in IDS:
        development=[s for s in IDS if s!=held]
        dev=clean[clean.participant_id!=held]
        for condition in conditions:
            outer=(clean[clean.participant_id==held] if condition=="clean" else
                   damaged[(damaged.participant_id==held)&(damaged.condition==condition)])
            bank=pd.concat([dev,outer],ignore_index=True)
            assert len(bank)==1376 and bank.sample_id.is_unique
            features=normalized_features(bank,development,keys)
            blocks={"kinect":features[:,:n],"qualisys":features[:,n:],"concatenation":features}
            for method in METHODS:
                x=aggregate_subjects(bank,blocks[method],IDS)
                alpha=float(saved.loc[(held,method),"selected_alpha"])
                p=score(x,y,[IDS.index(s) for s in development],IDS.index(held),alpha)
                if condition=="clean":
                    assert abs(p-saved.loc[(held,method),"prediction"])<1e-10
                rows.append({"condition":condition,"model":method,"held_out":held,
                             "rating":ratings[held],"prediction":p,
                             "absolute_error":abs(p-ratings[held]),"selected_alpha":alpha,
                             "cohort":"inferred_Bafa_1376"})
        print(held,"robustness complete",flush=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/"practitioner_predictions.csv",index=False)
    metrics=[]
    for (condition,model),group in frame.groupby(["condition","model"]):
        assert len(group)==12 and group.held_out.is_unique
        e=group.rating-group.prediction
        metrics.append({"condition":condition,"model":model,"n_practitioners":12,
                        "MAE":abs(e).mean(),"RMSE":np.sqrt(np.mean(e**2))})
    result=pd.DataFrame(metrics)
    base=result[result.condition=="clean"].set_index("model").MAE
    result["MAE_degradation_vs_clean"]=result.apply(lambda r:r.MAE-base[r.model],axis=1)
    result.to_csv(OUT/"condition_metrics.csv",index=False)
    print(result.to_string(index=False))


if __name__=="__main__":
    main()

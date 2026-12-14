"""CoRe published-method adaptation on the exact inferred V2 Bafa cohort."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.data.umons import ratings_from_metadata
from baselines.repetition import aggregate
from baselines.core import MotionCoRe, boundaries, predict, train
from baselines.protocol import IDS, SEEDS, inner_group


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "mbsa/results/common_cohort/core"


def run_one(seed, outer, matrix, rating):
    torch.manual_seed(seed)
    held = IDS[outer]
    inner = inner_group(outer)
    inner_index = [IDS.index(s) for s in inner]
    fit_index = [i for i in range(12) if i != outer and i not in inner_index]
    development = [i for i in range(12) if i != outer]
    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(matrix[fit_index])
    filled = imputer.transform(matrix)
    scaler = StandardScaler().fit(filled[fit_index])
    features = torch.tensor(scaler.transform(filled), device="cuda", dtype=torch.float32)
    target = torch.tensor(rating, device="cuda")
    edge = boundaries(rating[fit_index])
    model = MotionCoRe(matrix.shape[1]).cuda()
    initial = copy.deepcopy(model.state_dict())
    curve, best_epoch, inner_mae = train(model, features, target, fit_index, inner_index, edge)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(matrix[development])
    filled = imputer.transform(matrix)
    scaler = StandardScaler().fit(filled[development])
    features = torch.tensor(scaler.transform(filled), device="cuda", dtype=torch.float32)
    edge = boundaries(rating[development])
    model.load_state_dict(initial)
    train(model, features, target, development, [], edge, epochs=best_epoch)
    outcome = float(predict(model, features, target, development, [outer], edge)[0].clamp(0, 10))
    row = {"model": "CoRe2021_skeleton_adaptation", "seed": seed, "held_out": held,
           "rating": float(rating[outer]), "prediction": outcome,
           "absolute_error": abs(float(rating[outer])-outcome),
           "inner_validation": "|".join(inner), "best_inner_epoch": best_epoch,
           "best_inner_MAE": inner_mae, "cohort": "inferred_Bafa_1376",
           "input_modality": "Kinect"}
    return row, curve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-new-folds", type=int, default=36)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CoRe adaptation requires CUDA in the pytorch environment")
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(parents=True, exist_ok=True)
    bank = pd.read_parquet(ROOT / "data_processed/umons_feature_bank_v2.parquet")
    bank = bank[bank.gesture_id.between(6,13)]
    assert len(bank) == 1376
    columns = sorted(c for c in bank if c.startswith("k__") and c != "k__frame_count")
    matrix, coverage = aggregate(bank, IDS, columns, "median", gestures=range(6,14))
    assert coverage.any(axis=1).all()
    ratings = ratings_from_metadata(ROOT / "external/UMONS-TAICHI/Metadata.txt")
    rating = np.array([ratings[s] for s in IDS], np.float32)
    made = 0
    for seed in SEEDS:
        for outer, held in enumerate(IDS):
            path = OUT / f"{held}_seed{seed}.json"
            if path.exists() or made >= args.max_new_folds:
                continue
            row, curve = run_one(seed, outer, matrix, rating)
            path.write_text(json.dumps(row, indent=2) + "\n")
            pd.DataFrame(curve).to_csv(OUT / f"{held}_seed{seed}_inner_curve.csv", index=False)
            print(seed, held, row["prediction"], flush=True)
            made += 1
    rows = [json.loads(path.read_text()) for path in sorted(OUT.glob("P??_seed*.json"))]
    if rows:
        frame = pd.DataFrame(rows)
        assert not frame.duplicated(["seed", "held_out"]).any()
        frame.to_csv(OUT / "practitioner_predictions_by_seed.csv", index=False)
        if len(frame) == 36:
            avg = frame.groupby("held_out", as_index=False).agg(rating=("rating", "first"), prediction=("prediction", "mean"))
            avg["absolute_error"] = abs(avg.rating - avg.prediction)
            avg.to_csv(OUT / "practitioner_predictions.csv", index=False)
        print(len(frame), "of 36 seed-folds", flush=True)


if __name__ == "__main__":
    main()

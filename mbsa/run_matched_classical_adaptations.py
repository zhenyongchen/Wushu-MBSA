"""Run existing MIRFE and frozen MotionAGFormer adaptations on V2 Bafa IDs.

Both use all 11 development practitioners for inner leave-one-person-out
Ridge-alpha selection, matching the V2 selection unit. The models remain
Kinect-only adaptations and cannot isolate the value of multimodal input.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.umons import ratings_from_metadata
from baselines.embedding import aggregate as aggregate_embeddings
from baselines.mirfe import ALPHAS as MIRFE_ALPHAS, design, heights, predictor
from baselines.motionagformer import ALPHAS as MOTION_ALPHAS, model as motion_model
from baselines.protocol import IDS


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "mbsa" / "results" / "common_cohort"


def mirfe(held: str, bank: pd.DataFrame, rating: dict[str, float]) -> dict:
    columns = sorted(c for c in bank if c.startswith("k__") and c != "k__frame_count")
    development = [person for person in IDS if person != held]
    height = heights()
    errors = {alpha: [] for alpha in MIRFE_ALPHAS}
    for valid in development:
        fit = [person for person in development if person != valid]
        matrix, _ = design(bank, fit + [valid], columns, fit, height)
        for alpha in MIRFE_ALPHAS:
            estimator = predictor(alpha).fit(matrix[:-1], [rating[s] for s in fit])
            p = float(np.clip(estimator.predict(matrix[-1:])[0], 0, 10))
            errors[alpha].append(abs(p - rating[valid]))
    alpha = min(MIRFE_ALPHAS, key=lambda a: np.mean(errors[a]))
    matrix, _ = design(bank, development + [held], columns, development, height)
    estimator = predictor(alpha).fit(matrix[:-1], [rating[s] for s in development])
    prediction = float(np.clip(estimator.predict(matrix[-1:])[0], 0, 10))
    return {"model": "MIRFE_height_proxy", "held_out": held, "rating": rating[held],
            "prediction": prediction, "selected_alpha": alpha,
            "inner_practitioners": 11, "input_modality": "Kinect", "cohort": "inferred_Bafa_1376"}


def motion_table(cohort_ids: set[str]) -> pd.DataFrame:
    with np.load(ROOT / "data_processed/kinect_ssl_windows.npz") as z:
        sample_ids = z["sample_id"]
        people = z["participant_id"]
        gestures = z["gesture_id"]
    with np.load(ROOT / "v5/cache/motionagformer_pretrained_reps.npz") as z:
        reps = z["representation"]
        assert np.array_equal(people, z["participant_id"])
        assert np.array_equal(gestures, z["gesture_id"])
    keep = np.array([sid in cohort_ids for sid in sample_ids])
    assert keep.sum() == len(cohort_ids) == 1376
    return aggregate_embeddings(reps[keep], people[keep], gestures[keep]).loc[IDS]


def motion(held: str, table: pd.DataFrame, rating: dict[str, float]) -> dict:
    development = [person for person in IDS if person != held]
    errors = {alpha: [] for alpha in MOTION_ALPHAS}
    for valid in development:
        fit = [person for person in development if person != valid]
        for alpha in MOTION_ALPHAS:
            estimator = motion_model(alpha).fit(table.loc[fit], [rating[s] for s in fit])
            p = float(np.clip(estimator.predict(table.loc[[valid]])[0], 0, 10))
            errors[alpha].append(abs(p - rating[valid]))
    alpha = min(MOTION_ALPHAS, key=lambda a: np.mean(errors[a]))
    estimator = motion_model(alpha).fit(table.loc[development], [rating[s] for s in development])
    prediction = float(np.clip(estimator.predict(table.loc[[held]])[0], 0, 10))
    return {"model": "MotionAGFormer_frozen_Ridge", "held_out": held,
            "rating": rating[held], "prediction": prediction, "selected_alpha": alpha,
            "inner_practitioners": 11, "input_modality": "Kinect", "cohort": "inferred_Bafa_1376"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mirfe", "motion", "both"], default="both")
    parser.add_argument("--max-new-folds", type=int, default=12)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_parquet(ROOT / "data_manifests/umons_pang2025_cohort.parquet")
    cohort_ids = set(cohort.sample_id)
    bank = pd.read_parquet(ROOT / "data_processed/umons_feature_bank_v2.parquet")
    bank = bank[bank.sample_id.isin(cohort_ids)]
    assert len(bank) == 1376 and set(bank.sample_id) == cohort_ids
    rating = ratings_from_metadata(ROOT / "external/UMONS-TAICHI/Metadata.txt")
    table = motion_table(cohort_ids) if args.model in {"motion", "both"} else None
    tasks = (["mirfe", "motion"] if args.model == "both" else [args.model])
    for name in tasks:
        folder = OUT / name
        folder.mkdir(exist_ok=True)
        count = 0
        for held in IDS:
            target = folder / f"{held}.json"
            if target.exists() or count >= args.max_new_folds:
                continue
            row = mirfe(held, bank, rating) if name == "mirfe" else motion(held, table, rating)
            target.write_text(json.dumps(row, indent=2) + "\n")
            print(name, held, row["prediction"], flush=True)
            count += 1
        rows = [json.loads(path.read_text()) for path in sorted(folder.glob("P??.json"))]
        if rows:
            frame = pd.DataFrame(rows)
            assert frame.held_out.is_unique
            frame["absolute_error"] = abs(frame.rating - frame.prediction)
            frame.to_csv(folder / "practitioner_predictions.csv", index=False)
            print(name, f"{len(rows)}/12 folds", flush=True)


if __name__ == "__main__":
    main()

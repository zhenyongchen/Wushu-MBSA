"""Official pretrained MotionAGFormer frozen representation plus grouped Ridge."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.umons import ratings_from_metadata
from baselines.embedding import aggregate
from baselines.protocol import IDS, inner_group

ROOT = Path(__file__).resolve().parents[1]
ALPHAS = (.1, 1., 10., 100.)


def model(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def main():
    with np.load(ROOT / "v5/cache/motionagformer_pretrained_reps.npz") as saved:
        vectors = saved["representation"]
        ids = saved["participant_id"]
        gestures = saved["gesture_id"]
    assert len(vectors) == 1815 and np.isfinite(vectors).all()
    table = aggregate(vectors, ids, gestures)
    assert set(table.index) == set(IDS)
    rating = ratings_from_metadata(ROOT / "external/UMONS-TAICHI/Metadata.txt")
    rows = []
    for index, held in enumerate(IDS):
        inner = inner_group(index)
        training = sorted(set(IDS) - {held} - set(inner))
        y_train = [rating[s] for s in training]
        y_inner = np.array([rating[s] for s in inner])
        scores = []
        for alpha in ALPHAS:
            estimator = model(alpha).fit(table.loc[training], y_train)
            scores.append(float(np.mean(abs(estimator.predict(table.loc[inner]) - y_inner))))
        selected = ALPHAS[int(np.argmin(scores))]
        development = sorted(set(IDS) - {held})
        estimator = model(selected).fit(table.loc[development], [rating[s] for s in development])
        prediction = float(np.clip(estimator.predict(table.loc[[held]])[0], 0, 10))
        rows.append({"method": "MotionAGFormer2024_pretrained_frozen_Ridge",
                     "held_out": held, "inner_validation": "|".join(inner),
                     "rating": rating[held], "prediction": prediction,
                     "absolute_error": abs(rating[held] - prediction),
                     "selected_alpha": selected, "inner_validation_MAE": min(scores),
                     "evaluation_unit": "practitioner",
                     "source_checkpoint_task": "Human3.6M_2D_to_3D_pose"})
        print(held, prediction, flush=True)
    out = ROOT / "v5/reports/published_comparators"
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "motionagformer_practitioner_predictions.csv", index=False)
    error = frame.rating - frame.prediction
    summary = {"n_practitioners": len(frame), "MAE": float(abs(error).mean()),
               "RMSE": float(np.sqrt(np.mean(error**2))),
               "Pearson": float(frame.rating.corr(frame.prediction)),
               "Spearman": float(frame.rating.rank().corr(frame.prediction.rank())),
               "stochastic_seeds": "not_applicable_frozen_checkpoint_and_deterministic_Ridge",
               "exact_published_reproduction": False}
    (out / "motionagformer_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

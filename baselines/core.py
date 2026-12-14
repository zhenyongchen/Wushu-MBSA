"""CoRe group-aware pairwise regression adapted from official video method.

Official RegressTree is used; I3D video input is replaced by a compact
practitioner-level skeletal feature encoder. Pair targets are derived only from
the independently rated development practitioners.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from src.data.umons import ratings_from_metadata
from baselines.repetition import aggregate
from baselines.protocol import IDS, inner_group

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/CoRe"))
from models.RegressTree import RegressTree  # noqa: E402


class MotionCoRe(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_features, 128), nn.ReLU(),
                                     nn.Dropout(.2), nn.Linear(128, 128))
        self.tree = RegressTree(in_channel=257, hidden_channel=64, depth=3)

    def forward(self, target, exemplar, exemplar_rating):
        target = self.encoder(target)
        exemplar = self.encoder(exemplar)
        pair = torch.cat((target, exemplar, exemplar_rating[:, None] / 10), -1)
        log_probability, residual = self.tree(pair)
        return log_probability[-1].reshape(len(pair), 4), residual


def boundaries(rating):
    difference = abs(rating[:, None] - rating[None, :])
    positive = difference[difference > 0]
    middle = max(float(np.median(positive)), .1)
    maximum = max(float(np.max(positive)), middle + .1) + 1e-3
    return np.array([-maximum, -middle, 0, middle, maximum], np.float32)


def grouped_targets(delta, edges):
    group = torch.bucketize(delta, torch.tensor(edges[1:-1], device=delta.device))
    left = torch.tensor(edges[:-1], device=delta.device)[group]
    right = torch.tensor(edges[1:], device=delta.device)[group]
    position = ((delta - left) / (right - left).clamp_min(1e-6)).clamp(0, 1)
    return group, position


def predict(model, features, ratings, exemplar_ids, target_ids, edges):
    model.eval()
    target_index = torch.tensor([i for i in target_ids for _ in exemplar_ids], device="cuda")
    exemplar_index = torch.tensor(exemplar_ids * len(target_ids), device="cuda")
    with torch.no_grad():
        log_prob, residual = model(features[target_index], features[exemplar_index],
                                   ratings[exemplar_index])
        group = log_prob.argmax(-1)
        chosen = residual.gather(1, group[:, None]).squeeze(1).clamp(0, 1)
        edge = torch.tensor(edges, device="cuda")
        delta = edge[group] + (edge[group + 1] - edge[group]) * chosen
        score = ratings[exemplar_index] + delta
    return score.reshape(len(target_ids), len(exemplar_ids)).mean(-1)


def train(model, features, ratings, train_ids, validation_ids, edges, epochs=120, patience=15):
    target_index = torch.tensor([i for i in train_ids for j in train_ids if i != j], device="cuda")
    exemplar_index = torch.tensor([j for i in train_ids for j in train_ids if i != j], device="cuda")
    delta = ratings[target_index] - ratings[exemplar_index]
    group, position = grouped_targets(delta, edges)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.001)
    best, best_epoch, stale = float("inf"), 1, 0
    curve = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        log_probability, residual = model(features[target_index], features[exemplar_index],
                                           ratings[exemplar_index])
        selected = residual.gather(1, group[:, None]).squeeze(1)
        loss = F.nll_loss(log_probability, group) + F.mse_loss(selected, position)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite CoRe loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        validation_mae = np.nan
        if validation_ids:
            outcome = predict(model, features, ratings, train_ids, validation_ids, edges)
            validation_mae = float((outcome - ratings[validation_ids]).abs().mean())
            if validation_mae < best - 1e-8:
                best, best_epoch, stale = validation_mae, epoch, 0
            else:
                stale += 1
        curve.append({"epoch": epoch, "training_loss": float(loss.item()),
                      "validation_practitioner_MAE": validation_mae})
        if validation_ids and stale >= patience:
            break
    return curve, best_epoch, best


def main():
    torch.use_deterministic_algorithms(True)
    bank = pd.read_parquet(ROOT / "data_processed/umons_feature_bank_v2.parquet")
    columns = sorted(c for c in bank if c.startswith("k__") and c != "k__frame_count")
    matrix, _ = aggregate(bank, IDS, columns, "median")
    ratings_dict = ratings_from_metadata(ROOT / "external/UMONS-TAICHI/Metadata.txt")
    rating = np.array([ratings_dict[s] for s in IDS], np.float32)
    outputs = []
    out = ROOT / "v5/reports/published_comparators/core"
    out.mkdir(parents=True, exist_ok=True)
    for seed in (42, 123, 2026):
        for outer, held in enumerate(IDS):
            torch.manual_seed(seed)
            inner = inner_group(outer)
            inner_index = [IDS.index(s) for s in inner]
            train_index = [i for i in range(12) if i != outer and i not in inner_index]
            dev_index = [i for i in range(12) if i != outer]
            imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(matrix[train_index])
            inner_filled = imputer.transform(matrix)
            scaler = StandardScaler().fit(inner_filled[train_index])
            inner_features = torch.tensor(scaler.transform(inner_filled), device="cuda", dtype=torch.float32)
            target = torch.tensor(rating, device="cuda")
            edge = boundaries(rating[train_index])
            model = MotionCoRe(matrix.shape[1]).cuda()
            initial = copy.deepcopy(model.state_dict())
            curve, best_epoch, inner_mae = train(model, inner_features, target,
                                                  train_index, inner_index, edge)
            imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(matrix[dev_index])
            filled = imputer.transform(matrix)
            scaler = StandardScaler().fit(filled[dev_index])
            features = torch.tensor(scaler.transform(filled), device="cuda", dtype=torch.float32)
            edge = boundaries(rating[dev_index])
            model.load_state_dict(initial)
            train(model, features, target, dev_index, [], edge, epochs=best_epoch)
            outcome = float(predict(model, features, target, dev_index, [outer], edge)[0].clamp(0, 10))
            outputs.append({"method": "CoRe2021_skeleton_adaptation", "seed": seed,
                            "held_out": held, "inner_validation": "|".join(inner),
                            "rating": rating[outer], "prediction": outcome,
                            "absolute_error": abs(rating[outer] - outcome),
                            "best_inner_epoch": best_epoch, "best_inner_MAE": inner_mae,
                            "evaluation_unit": "practitioner"})
            pd.DataFrame(outputs).to_csv(out / "practitioner_predictions.csv", index=False)
            pd.DataFrame(curve).to_csv(out / f"{held}_seed{seed}_inner_curve.csv", index=False)
            torch.save({"model": model.cpu().state_dict(), "held_out": held, "seed": seed,
                        "inner_validation": inner, "group_edges": edge},
                       out / f"{held}_seed{seed}_head.pt")
            print(seed, held, outcome, flush=True)
    frame = pd.DataFrame(outputs)
    metrics = frame.groupby("seed").apply(
        lambda f: pd.Series({"n_practitioners": len(f), "MAE": f.absolute_error.mean(),
                             "RMSE": np.sqrt(np.mean((f.rating-f.prediction)**2)),
                             "Pearson": f.rating.corr(f.prediction),
                             "Spearman": f.rating.rank().corr(f.prediction.rank())}),
        include_groups=False)
    metrics.to_csv(out / "seed_metrics.csv")
    print(metrics.to_string())


if __name__ == "__main__":
    main()

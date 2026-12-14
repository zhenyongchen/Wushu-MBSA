"""Held-out synthetic-damage routing diagnostics without expertise targets."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from src.data.umons import ratings_from_metadata
from .feature_gate import FeatureReliability, comparable_keys


def replace_sensor(base, damage, sensor, keys):
    result = base.copy()
    damaged = damage.set_index("sample_id")
    positions = result.sample_id.isin(damaged.index)
    names = result.loc[positions, "sample_id"]
    for key in keys + ["joint_valid_fraction", "gap_fraction_over_1p5x",
                       "pelvis_speed_spike_fraction"]:
        source = "f__" + key
        target = ("k__" if sensor == "kinect" else "q__") + key
        if source in damaged and target in result:
            result.loc[positions, target] = damaged.loc[names, source].to_numpy()
    return result


def main():
    clean = pd.read_parquet("data_processed/umons_feature_bank_v2.parquet")
    damage = pd.read_parquet("data_processed/v2_corruption_bank.parquet")
    keys = comparable_keys(clean.columns)
    ids = sorted(ratings_from_metadata("external/UMONS-TAICHI/Metadata.txt"))
    rows = []
    for held in ids:
        train = [s for s in ids if s != held]
        model = FeatureReliability().fit(clean, damage, train, keys)
        held_clean = clean.loc[clean.participant_id == held].copy()
        clean_weights = model.weights(held_clean)
        for sensor in ("kinect", "qualisys"):
            for severity in ("mild", "severe"):
                subset = damage.loc[(damage.participant_id == held) &
                                    (damage.sensor == sensor) &
                                    (damage.severity == severity)]
                modified = replace_sensor(held_clean, subset, sensor, keys)
                damaged_weights = model.weights(modified)[sensor]
                change = damaged_weights - clean_weights[sensor]
                clean_z, _ = model._pair(held_clean, sensor)
                damaged_z, _ = model._pair(modified, sensor)
                target = np.exp(-np.abs(damaged_z - clean_z))
                correlation = spearmanr(damaged_weights.ravel(), target.ravel()).statistic
                rows.append({"participant_id": held, "sensor": sensor,
                             "severity": severity, "mean_weight_change": float(change.mean()),
                             "fraction_feature_weights_decreased": float((change < 0).mean()),
                             "known_damage_target_spearman": float(correlation),
                             "n_clip_features": int(change.size)})
        print(held, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv("reports/v2_reliability_routing_subjects.csv", index=False)
    summary = frame.groupby(["sensor", "severity"])[[
        "mean_weight_change", "fraction_feature_weights_decreased",
        "known_damage_target_spearman"]].mean()
    summary.to_csv("reports/v2_reliability_routing_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()

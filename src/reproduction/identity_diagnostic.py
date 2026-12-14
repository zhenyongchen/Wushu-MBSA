"""Label-free practitioner recognition from angle features across source clips."""
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score


def main():
    meta = pd.read_parquet("data_processed/pang2025_feature_metadata.parquet")
    x = np.load("data_processed/pang2025_uniform32_angles.npy").reshape(len(meta), -1)
    chosen = meta.gesture_id.between(6, 13).to_numpy()
    meta, x = meta.loc[chosen].reset_index(drop=True), x[chosen]
    identities = meta.participant_id.to_numpy()
    source_group = meta.sample_id.str.extract(r"^(P\d{2}T\d{2}C\d{2})")[0].to_numpy()
    prediction = np.empty(len(meta), dtype=object)
    for group in sorted(set(source_group)):
        train, test = source_group != group, source_group == group
        assert set(identities[test]) <= set(identities[train])
        model = KNeighborsClassifier(n_neighbors=5)
        model.fit(x[train], identities[train])
        prediction[test] = model.predict(x[test])
    result = pd.DataFrame({"sample_id": meta.sample_id, "source_clip_group": source_group,
                           "true_practitioner": identities, "predicted_practitioner": prediction})
    result.to_csv("reports/reproduction/identity_predictions_bafa.csv", index=False)
    summary = pd.DataFrame([{"cohort": "bafa1376_inferred", "protocol": "leave_one_source_clip_group_out",
                             "n_source_groups": len(set(source_group)), "n_practitioners": len(set(identities)),
                             "accuracy": accuracy_score(identities, prediction),
                             "balanced_accuracy": balanced_accuracy_score(identities, prediction),
                             "chance_uniform": 1/len(set(identities))}])
    summary.to_csv("reports/reproduction/identity_diagnostic_bafa.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

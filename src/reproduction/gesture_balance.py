"""Gesture-balanced strict LOSO sensitivity on saved held-out clip predictions."""
from pathlib import Path
import pandas as pd
from .metrics import evaluate


def main():
    out = Path("reports/reproduction")
    sources = [
        ("uniform", "subject_recording_predictions_bafa.csv"),
        ("dtw_training_highest", "dtw_subject_recording_predictions_bafa.csv"),
        ("dtw_training_medoid", "dtw_subject_recording_predictions_bafa_training_medoid.csv"),
        ("adaptive_training_only", "training_ensemble_recording_predictions_bafa.csv"),
    ]
    rows = []
    for representation, path in sources:
        if not (out/path).exists():
            continue
        clips = pd.read_csv(out/path)
        if "model" not in clips:
            clips["model"] = representation
        gesture = clips.groupby(["model", "participant_id", "gesture_id"], as_index=False).agg(
            rating=("rating", "first"), prediction=("prediction", "mean"))
        people = gesture.groupby(["model", "participant_id"], as_index=False).agg(
            rating=("rating", "first"), prediction=("prediction", "mean"),
            represented_gestures=("gesture_id", "nunique"))
        people["representation"] = representation
        people["absolute_error"] = abs(people.rating-people.prediction)
        rows.append(people)
    frame = pd.concat(rows, ignore_index=True)
    frame.to_csv(out / "subject_predictions_gesture_balanced_bafa.csv", index=False)
    metrics = []
    for (mode, model), d in frame.groupby(["representation", "model"]):
        metrics.append({"representation": mode, "model": model, "cohort": "bafa1376_inferred",
                        "aggregation": "gesture_balanced_mean", **evaluate(d.rating, d.prediction)})
    pd.DataFrame(metrics).to_csv(out / "subject_loso_gesture_balanced_metrics_bafa.csv", index=False)
    print(pd.DataFrame(metrics)[["representation","model","MAE"]].to_string(index=False))


if __name__ == "__main__":
    main()

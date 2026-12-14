"""Audit UI-PRMD score identities and build paired repetition descriptors."""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data_raw/UI-PRMD"
OUT = ROOT / "mbsa/ui_prmd/results"
PATTERN = re.compile(r"Subject\s+(\d+)\s+\((\d+) repetitions\):\s*([\d, ]*)")


def load(z: zipfile.ZipFile, name: str, delimiter: str | None = ",") -> np.ndarray:
    return np.loadtxt(io.BytesIO(z.read(name)), delimiter=delimiter, ndmin=2)


def describe(matrix: np.ndarray, prefix: str) -> dict[str, float]:
    """Static kinematics and temporal summaries, independent of scores."""
    matrix = np.asarray(matrix, float)
    matrix[~np.isfinite(matrix)] = np.nan
    n, d = matrix.shape
    result = {prefix + "frames": float(n), prefix + "channels": float(d),
              prefix + "finite_fraction": float(np.isfinite(matrix).mean())}
    for group in range(0, d, 3):
        block = matrix[:, group:group + 3]
        if not np.isfinite(block).any():
            values = [np.nan] * 7
        else:
            speed = np.diff(block, axis=0)
            means = np.nanmean(block, axis=0)
            values = [float(np.nanmean(means)), float(np.nanstd(block)),
                      float(np.nanpercentile(block, 95) - np.nanpercentile(block, 5)),
                      float(np.sqrt(np.nanmean(speed**2))),
                      float(np.nanmean(block[:max(1, n // 3)])),
                      float(np.nanmean(block[n // 3: max(n // 3 + 1, 2 * n // 3)])),
                      float(np.nanmean(block[2 * n // 3:]))]
        for suffix, value in zip(("mean", "sd", "range90", "velocity_rms", "early", "middle", "late"), values):
            result[f"{prefix}group_{group // 3:02d}_{suffix}"] = value
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reduced = zipfile.ZipFile(RAW / "Reduced Data.zip")
    segmented = zipfile.ZipFile(RAW / "Segmented Movements.zip")
    incorrect_segmented = zipfile.ZipFile(RAW / "Incorrect Segmented Movements.zip")
    description = reduced.read("Reduced Data/Data Description.txt").decode("utf-8", "replace")
    all_names = set(segmented.namelist())
    incorrect_names = set(incorrect_segmented.namelist())
    records = []
    features = []
    exercise = None
    mapping: dict[int, list[tuple[int, int]]] = {}
    for line in description.splitlines():
        match_exercise = re.match(r"e(\d{2})\s*\(", line.strip())
        if match_exercise:
            exercise = int(match_exercise.group(1))
            mapping[exercise] = []
            continue
        match = PATTERN.search(line)
        if match and exercise is not None:
            subject, declared, repeats = int(match.group(1)), int(match.group(2)), match.group(3)
            repeat_numbers = [int(v) for v in re.findall(r"\d+", repeats)]
            if declared != len(repeat_numbers):
                raise ValueError(f"Description mismatch: exercise {exercise}, subject {subject}")
            mapping[exercise].extend((subject, episode) for episode in repeat_numbers)
    assert sorted(mapping) == list(range(1, 11))
    for exercise, pairs in mapping.items():
        e = f"{exercise:02d}"
        scores = {}
        for kind in ("Correct", "Incorrect"):
            path = f"Reduced Data/Data and Scores csv/{kind}_score_S{exercise}.csv"
            score = load(reduced, path).ravel()
            assert len(score) == len(pairs), (exercise, kind, len(score), len(pairs))
            scores[kind] = score
        for idx, (subject, episode) in enumerate(pairs, 1):
            for kind in ("Correct", "Incorrect"):
                stem = f"m{exercise:02d}_s{subject:02d}_e{episode:02d}"
                tail = "_inc" if kind == "Incorrect" else ""
                archive = incorrect_segmented if tail else segmented
                archive_root = "Incorrect Segmented Movements" if tail else "Segmented Movements"
                available = incorrect_names if tail else all_names
                paths = {f"{sensor.lower()}_{measure.lower()}":
                         f"{archive_root}/{sensor}/{measure}/{stem}_{measure.lower()}{tail}.txt"
                         for sensor in ("Kinect", "Vicon") for measure in ("Angles", "Positions")}
                missing = [p for p in paths.values() if p not in available]
                if missing:
                    raise ValueError(f"Missing paired recording: {missing}")
                values = {}
                for key, path in paths.items():
                    values.update(describe(load(archive, path), key + "_"))
                sample = f"e{exercise:02d}_s{subject:02d}_r{episode:02d}_{kind.lower()}"
                records.append({"sample_id": sample, "exercise": exercise, "subject": subject,
                                "episode": episode, "condition": kind.lower(), "score": float(scores[kind][idx - 1]),
                                "reduced_index": idx, **paths})
                features.append({"sample_id": sample, **values})
        print(f"Exercise {exercise}: {len(pairs)} correct and {len(pairs)} incorrect paired repetitions", flush=True)
    manifest = pd.DataFrame(records)
    bank = pd.DataFrame(features)
    assert len(manifest) == len(bank) == 1326
    assert manifest.sample_id.is_unique and bank.sample_id.is_unique
    assert manifest.subject.nunique() == 10
    assert manifest.score.between(0, 1).all()
    manifest.to_csv(OUT / "sample_manifest.csv", index=False)
    bank.to_parquet(OUT / "feature_bank.parquet", index=False)
    summary = {"samples": len(manifest), "subjects": sorted(manifest.subject.unique().tolist()),
               "exercise_counts": manifest.groupby("exercise").size().to_dict(),
               "score_range": [float(manifest.score.min()), float(manifest.score.max())],
               "paired_sensor_files_verified": len(manifest) * 4,
               "feature_columns": bank.shape[1] - 1,
               "median_sensor_duration_difference_seconds": float(np.median(abs(bank.kinect_angles_frames / 30 - bank.vicon_angles_frames / 100))),
               "p90_sensor_duration_difference_seconds": float(np.quantile(abs(bank.kinect_angles_frames / 30 - bank.vicon_angles_frames / 100), .9)),
               "paired_duration_difference_over_0p25s": int(np.sum(abs(bank.kinect_angles_frames / 30 - bank.vicon_angles_frames / 100) > .25)),
               "score_provenance": "Released computational quality labels. Authors' example GMM/autoencoder code pools correct repetitions across subjects; per-subject generation lineage for all exercise scores is unverified."}
    (OUT / "audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()

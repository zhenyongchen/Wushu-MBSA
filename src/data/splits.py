"""Immutable subject-level splits; no sample-level random splitting."""
import json
from pathlib import Path


def loso_folds(participants):
    ids = sorted(set(participants))
    if len(ids) != len(participants) or len(ids) != 12:
        raise ValueError("Expected 12 distinct participant IDs")
    if any(not x.startswith("P") or len(x) != 3 or not x[1:].isdigit() for x in ids):
        raise ValueError("Malformed participant ID")
    return [{"test": [held], "development": [x for x in ids if x != held]}
            for held in ids]


def save_folds(participants, path):
    folds = loso_folds(participants)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(folds, indent=2) + "\n")
    return folds

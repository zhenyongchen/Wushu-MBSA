"""Audit segmented archives without assuming cross-sensor synchronization."""
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
import pandas as pd
from .umons import parse_kinect

STEM = re.compile(r"(P\d{2}T\d{2}C\d{2}G(\d{2})D(\d{2})S(\d{2}))", re.I)


def build_manifest(root, output):
    root, output = Path(root), Path(output)
    kpath, qpath = root / "Segmented_Kinect.zip", root / "Segmented_C3D.zip"
    if not kpath.exists():
        raise FileNotFoundError(kpath)
    kzip = zipfile.ZipFile(kpath)
    qzip = zipfile.ZipFile(qpath) if qpath.exists() else None
    qnames = {STEM.search(n).group(1): n for n in qzip.namelist()
              if STEM.search(n) and n.lower().endswith(".c3d")} if qzip else {}
    records = []
    for name in sorted(kzip.namelist()):
        if not name.lower().endswith(".txt") or name.lower().endswith("license.txt"):
            continue
        match = STEM.search(name)
        if not match:
            raise ValueError(f"Unrecognized sequence path: {name}")
        sample_id, gesture, direction, repeat = match.groups()
        flags = []
        try:
            pose = parse_kinect(kzip.read(name))
            frames = len(pose["frame_timestamps"])
            t0, t1 = pose["frame_timestamps"][[0, -1]]
            fps = (frames - 1) / (t1 - t0) if frames > 1 else None
            if frames < 2:
                flags.append("too_short")
            if not pose["joint_valid"].all():
                flags.append("missing_kinect_joints")
        except Exception as exc:
            frames, t0, t1, fps = 0, None, None, None
            flags.append("malformed_kinect:" + type(exc).__name__)
        qname = qnames.get(sample_id)
        records.append({"sample_id": sample_id, "participant_id": sample_id[:3],
                        "gesture_id": int(gesture), "direction_id": int(direction),
                        "repetition_id": int(repeat), "kinect_path": name,
                        "qualisys_path": qname, "t_start": t0, "t_end": t1,
                        "fps_k": fps, "fps_q": None, "n_frames_k": frames,
                        "n_frames_q": None,
                        "pairing_status": "candidate_unverified" if qname else "no_qualisys_candidate",
                        "quality_flags": flags})
    frame = pd.DataFrame(records)
    if frame.empty or frame.sample_id.duplicated().any():
        raise ValueError("Empty manifest or duplicate sample IDs")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    report = {"kinect_sequences": len(frame),
              "participants": sorted(frame.participant_id.unique().tolist()),
              "gesture_ids": sorted(frame.gesture_id.unique().tolist()),
              "qualisys_filename_candidates": int(frame.qualisys_path.notna().sum()),
              "verified_sensor_pairs": 0,
              "quality_flag_counts": dict(Counter(x for flags in frame.quality_flags for x in flags)),
              "archive_crc_kinect": kzip.testzip(),
              "archive_crc_qualisys": qzip.testzip() if qzip else None}
    output.with_suffix(".audit.json").write_text(json.dumps(report, indent=2))
    return report

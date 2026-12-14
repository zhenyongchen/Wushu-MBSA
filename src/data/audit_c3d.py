"""Inventory C3D members and inspect representative native metadata."""
import argparse
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd
from .c3d import read_c3d_zip_member

STEM = re.compile(r"(P\d{2}T\d{2}C\d{2}G\d{2}D\d{2}S\d{2})", re.I)


def audit(archive, manifest, output):
    frame = pd.read_parquet(manifest)
    with zipfile.ZipFile(archive) as zf:
        names = [name for name in zf.namelist() if name.lower().endswith(".c3d")]
        mapped = defaultdict(list)
        unmatched_names = []
        for name in names:
            match = STEM.search(name)
            if match:
                mapped[match.group(1).upper()].append(name)
            else:
                unmatched_names.append(name)
        duplicates = {key: value for key, value in mapped.items() if len(value) > 1}
        frame["qualisys_path"] = frame.sample_id.map(
            lambda x: mapped.get(x, [None])[0] if len(mapped.get(x, [])) == 1 else None)
        frame["pairing_status"] = frame.sample_id.map(
            lambda x: "candidate_unverified" if len(mapped.get(x, [])) == 1 else
            "ambiguous_c3d" if len(mapped.get(x, [])) > 1 else "no_qualisys_candidate")
        representatives = {}
        for participant, rows in frame.loc[frame.qualisys_path.notna()].groupby("participant_id"):
            name = rows.qualisys_path.iloc[0]
            try:
                pose = read_c3d_zip_member(zf, name)
                representatives[participant] = {
                    "file": name, "marker_count": len(pose["joint_names"]),
                    "marker_names": pose["joint_names"], "native_units": pose["native_units"],
                    "fps": pose["fps"], "first_frame": pose["first_frame"],
                    "last_frame": pose["last_frame"],
                    "valid_fraction": float(pose["joint_valid"].mean())}
            except Exception as exc:
                representatives[participant] = {"file": name, "error": repr(exc)}
        crc_bad_member = zf.testzip()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"c3d_members": len(names), "unrecognized_members": unmatched_names,
              "duplicate_canonical_ids": duplicates,
              "candidate_pairs": int((frame.pairing_status == "candidate_unverified").sum()),
              "status_counts": dict(Counter(frame.pairing_status)),
              "representative_metadata": representatives,
              "archive_crc_bad_member": crc_bad_member,
              "verified_pairs": 0}
    output.write_text(json.dumps(report, indent=2))
    frame.to_parquet("data_manifests/umons_paired_sequences.parquet", index=False)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", default="data_raw/UMONS-TAICHI/Segmented_C3D.zip")
    parser.add_argument("--manifest", default="data_manifests/umons_sequences.parquet")
    parser.add_argument("--report", default="reports/c3d_audit.json")
    args = parser.parse_args()
    print(audit(args.archive, args.manifest, args.report))


if __name__ == "__main__":
    main()

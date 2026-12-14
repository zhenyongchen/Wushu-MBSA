"""Full segmented C3D archive and marker residual audit without rewriting data."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import zipfile
import numpy as np
import pandas as pd

from src.data.c3d import read_c3d_zip_member

ARCHIVE = Path("data_raw/UMONS-TAICHI/Segmented_C3D.zip")
OUT = Path("reports/multimodal")
STEM = re.compile(r"(P\d{2}T\d{2}C\d{2}G\d{2}D\d{2}S\d{2})", re.I)
EXPECTED_MD5 = "6b2746280984014fb18a59f38d0a95d2"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    md5 = hashlib.md5()
    with ARCHIVE.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            md5.update(chunk)
    if md5.hexdigest() != EXPECTED_MD5:
        raise ValueError("Official C3D archive MD5 mismatch")
    rows, errors = [], []
    marker = defaultdict(lambda: {"frames": 0, "valid": 0, "residual_zero": 0,
                                  "residual_negative": 0, "camera_positive": 0,
                                  "xyz_all_zero": 0})
    with zipfile.ZipFile(ARCHIVE) as zf:
        names = sorted(n for n in zf.namelist() if n.lower().endswith(".c3d"))
        for index, name in enumerate(names):
            match = STEM.search(name)
            try:
                pose = read_c3d_zip_member(zf, name)
                xyz = pose["coords"]
                residual = pose["point_residual"]
                camera = pose["camera_mask"]
                valid = pose["joint_valid"]
                zero = np.all(xyz == 0, axis=-1)
                native = xyz * (1000 if pose["native_units"] == "mm" else 1)
                rows.append({"sample_id": match.group(1).upper() if match else "",
                             "participant_id": match.group(1)[:3].upper() if match else "",
                             "archive_path": name, "marker_count": len(pose["joint_names"]),
                             "frames": len(xyz), "point_rate_hz": pose["fps"],
                             "point_units": pose["native_units"],
                             "first_frame": pose["first_frame"], "last_frame": pose["last_frame"],
                             "duration_s": float((len(xyz) - 1) / pose["fps"]),
                             "residual_min": float(np.nanmin(residual)),
                             "residual_max": float(np.nanmax(residual)),
                             "residual_zero_fraction": float(np.mean(residual == 0)),
                             "residual_negative_fraction": float(np.mean(residual < 0)),
                             "missing_by_residual_fraction": float(np.mean(~valid)),
                             "camera_positive_fraction": float(np.mean(camera > 0)),
                             "xyz_all_zero_fraction": float(np.mean(zero)),
                             "native_coordinate_min": float(np.nanmin(native)),
                             "native_coordinate_max": float(np.nanmax(native)),
                             "finite_coordinate_fraction": float(np.mean(np.isfinite(xyz)))})
                for i, label in enumerate(pose["joint_names"]):
                    m = marker[label]
                    m["frames"] += len(xyz)
                    m["valid"] += int(valid[:, i].sum())
                    m["residual_zero"] += int((residual[:, i] == 0).sum())
                    m["residual_negative"] += int((residual[:, i] < 0).sum())
                    m["camera_positive"] += int((camera[:, i] > 0).sum())
                    m["xyz_all_zero"] += int(zero[:, i].sum())
            except Exception as exc:
                errors.append({"archive_path": name, "error": repr(exc)})
            if (index + 1) % 250 == 0:
                print(index + 1, "/", len(names), flush=True)
        crc_bad = zf.testzip()
    pd.DataFrame(rows).to_csv(OUT / "c3d_recording_manifest.csv", index=False)
    inventory = pd.DataFrame([{"marker": label, **m,
                               "residual_zero_fraction": m["residual_zero"] / m["frames"],
                               "residual_negative_fraction": m["residual_negative"] / m["frames"],
                               "camera_positive_fraction": m["camera_positive"] / m["frames"],
                               "xyz_all_zero_fraction": m["xyz_all_zero"] / m["frames"]}
                              for label, m in sorted(marker.items())])
    inventory.to_csv(OUT / "marker_inventory.csv", index=False)
    inventory[["marker", "frames", "valid", "residual_zero_fraction",
               "residual_negative_fraction", "camera_positive_fraction",
               "xyz_all_zero_fraction"]].to_csv(OUT / "marker_quality.csv", index=False)
    report = {"archive_size_bytes": ARCHIVE.stat().st_size, "md5": md5.hexdigest(),
              "expected_md5": EXPECTED_MD5, "crc_bad_member": crc_bad,
              "c3d_members": len(names), "parsed_recordings": len(rows),
              "parse_errors": errors, "unique_markers": len(marker),
              "point_array_interpretation": "c3d.Reader frame_points [markers,5]; columns xyz,residual,camera",
              "ezc3d_probe_result": "failed: DATA_START is not present in ROTATION",
              "residual_zero_fraction_overall": float(np.mean([r["residual_zero_fraction"] for r in rows])),
              "camera_positive_fraction_overall": float(np.mean([r["camera_positive_fraction"] for r in rows]))}
    (OUT / "c3d_integrity.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("c3d_members", "parsed_recordings",
                                              "unique_markers", "crc_bad_member",
                                              "residual_zero_fraction_overall")}, indent=2))


if __name__ == "__main__":
    main()

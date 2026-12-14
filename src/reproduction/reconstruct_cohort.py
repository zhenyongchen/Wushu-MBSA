"""Version complete UMONS and count-matched Bafa cohorts."""
from pathlib import Path
import hashlib
import zipfile
import pandas as pd


def main():
    out = Path("reports/reproduction")
    out.mkdir(parents=True, exist_ok=True)
    source = pd.read_parquet("data_manifests/umons_sequences.parquet")
    assert len(source) == 1815 and source.sample_id.is_unique
    complete = source.copy()
    complete["cohort_version"] = "umons_complete_v1"
    complete.to_parquet("data_manifests/umons_complete_cohort.parquet", index=False)
    # UMONS Table 3 maps Bafa to G06–G13; count exactly matches Pang's 1,376.
    approximate = source.loc[source.gesture_id.between(6, 13)].copy()
    assert len(approximate) == 1376
    approximate["published_membership"] = "inferred_Bafa_G06_to_G13"
    approximate["cohort_version"] = "pang2025_Bafa_count_matched_v2"
    approximate.to_parquet("data_manifests/umons_pang2025_cohort.parquet", index=False)
    counts = source.groupby(["gesture_id", "direction_id"]).size().rename("complete_count").reset_index()
    counts["published_equivalent_count"] = counts.apply(
        lambda r: r.complete_count if 6 <= r.gesture_id <= 13 else 0, axis=1)
    counts["inferred_excluded_count"] = counts.complete_count-counts.published_equivalent_count
    counts.to_csv(out / "cohort_comparison.csv", index=False)
    hashes = []
    with zipfile.ZipFile("data_raw/UMONS-TAICHI/Segmented_Kinect.zip") as archive:
        for row in source.itertuples(index=False):
            hashes.append((row.sample_id, hashlib.sha256(archive.read(row.kinect_path)).hexdigest(),
                           row.n_frames_k, row.gesture_id, row.direction_id))
    content = pd.DataFrame(hashes, columns=["sample_id", "sha256", "n_frames",
                                           "gesture_id", "direction_id"])
    content.to_csv(out / "recording_integrity.csv", index=False)
    content.loc[content.duplicated("sha256", keep=False)].to_csv(
        out / "duplicate_recordings.csv", index=False)
    excluded = source.loc[~source.gesture_id.between(6, 13), ["sample_id", "gesture_id"]].copy()
    excluded["reason"] = "Wu gong G01–G05; Pang describes Bafa only"
    excluded["source_evidence"] = "UMONS source paper Table 3; Pang data description"
    excluded.to_csv(out / "excluded_recordings.csv", index=False)
    (out / "dataset_reconstruction.md").write_text(
        "# UMONS cohort reconstruction\n\n"
        "Pang et al. report 1,376 Kinect Bafa segments. The [UMONS source paper "
        "Table 3](https://orbi.umons.ac.be/bitstream/20.500.12907/42149/1/1-s2.0-S2352340918305948-main.pdf) "
        "maps Bafa to G06–G13. Exactly 1,376 of the 1,815 verified Kinect "
        "segments have these IDs. The other 439 are Wu gong G01–G05. This "
        "is a strongly supported count-matched published-equivalent cohort, "
        "but Pang's code publishes no UMONS IDs, so exact identity remains "
        "unverified. No quality exclusion was invented.\n\n"
        f"Byte-identical Kinect segments found: {int(content.duplicated('sha256', keep=False).sum())}; "
        f"shortest segment: {int(content.n_frames.min())} frames; "
        f"shortest Bafa segment: {int(content.loc[content.gesture_id.between(6, 13), 'n_frames'].min())} frames. "
        "Neither observation indicates another exclusion rule.\n\n"
        "The ratings in the existing project are the 12 mean expert scores "
        "from the official UMONS Metadata.txt.\n",
        encoding="utf8")
    print(f"complete={len(complete)} Bafa_published_equivalent={len(approximate)}")


if __name__ == "__main__":
    main()

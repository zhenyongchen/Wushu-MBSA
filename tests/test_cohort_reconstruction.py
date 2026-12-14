import pandas as pd


def test_bafa_count_and_complement():
    bafa = pd.read_parquet("data_manifests/umons_pang2025_cohort.parquet")
    full = pd.read_parquet("data_manifests/umons_complete_cohort.parquet")
    assert len(bafa) == 1376 and len(full) == 1815
    assert set(bafa.gesture_id) == set(range(6, 14))
    assert set(bafa.sample_id) <= set(full.sample_id)
    assert len(set(full.sample_id)-set(bafa.sample_id)) == 439

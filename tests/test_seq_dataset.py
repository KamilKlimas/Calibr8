from pathlib import Path

import pandas as pd
import pytest

from winprob.seq.dataset import FEATURE_COLUMNS, SequenceDataset

PARQUET = Path(r"C:\Users\kamil\Desktop\WakacjeProjekt\data\dataset.parquet")


@pytest.mark.skipif(not PARQUET.exists(), reason="Parquet file not found")
def test_seq_dataset():
    snaps = pd.read_parquet(PARQUET)
    dataset = SequenceDataset(snaps)

    uniqe_pairs = snaps.groupby(["id_match", "id_round"]).ngroups
    assert uniqe_pairs == len(dataset)

    x, y, t = dataset[0]

    assert x.shape[1] == len(FEATURE_COLUMNS)
    assert x.shape[0] == y.shape[0] == t

    total_snaps = sum(item[2] for item in dataset)
    assert total_snaps == len(snaps)

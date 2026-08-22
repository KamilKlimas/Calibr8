import pandas as pd
import pytest

from winprob.paths import DATA_DIR, DEMO_DIR


@pytest.fixture(scope="session")
def demo_path():
    path = DEMO_DIR / "ninjas-in-pyjamas-vs-k27-m1-ancient.dem"
    if not path.exists():
        pytest.skip(f"Demo file missing: {path}")
    return path


@pytest.fixture(scope="module")
def dataset_df():
    path = DATA_DIR / "dataset.parquet"
    if not path.exists():
        pytest.skip(f"Dataset file missing: {path}")

    return pd.read_parquet(path)

from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from winprob.core.state import FEATURE_COLUMNS
from winprob.seq.artifacts import save_fold_artifact
from winprob.seq.model import SequenceModel

N_FEATURES = len(FEATURE_COLUMNS)


def make_model(hidden_size=8, num_layers=1):
    torch.manual_seed(0)
    return SequenceModel(
        input_size=N_FEATURES, hidden_size=hidden_size, num_layers=num_layers
    )


def make_scaler(n_rows=32):
    rng = np.random.default_rng(0)
    scaler = StandardScaler()
    scaler.fit(rng.normal(size=(n_rows, N_FEATURES)))
    return scaler


def make_meta(test_match_ids, n_rows, hidden_size=8, num_layers=1, temperature=1.0):
    return {
        "feature_columns": FEATURE_COLUMNS,
        "test_match_ids": test_match_ids,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "n_rows": n_rows,
        "temperature": temperature,
    }


def save_fold(
    models_dir: Path,
    fold: int,
    test_match_ids: list[int],
    n_rows: int,
    temperature: float = 1.0,
):
    meta = make_meta(test_match_ids, n_rows=n_rows, temperature=temperature)
    return save_fold_artifact(make_model(), make_scaler(), fold, models_dir, meta)

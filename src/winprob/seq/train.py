"""Training loop for the sequential model.

`prepare_fold` turns a fold's row indices into scaled data loaders, `train_model`
runs the loop, and `masked_bce_loss` is the piece that keeps padding out of the
gradient. `seq/run.py` and `seq/calibrate.py` drive these rather than owning loops of
their own.

Running this module directly trains a single fold as a smoke test.
"""

import logging
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from winprob.core.state import FEATURE_COLUMNS
from winprob.eval.splits import group_kfold_split
from winprob.paths import DATA_DIR
from winprob.seq.dataset import SequenceDataset, collate_fn
from winprob.seq.model import SequenceModel

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """Seeds the Python, NumPy and torch random number generators.

    Covers the shuffling done by `DataLoader`, which draws from torch's global
    generator.

    Does not touch CUDA seeds or cuDNN determinism flags, so it is enough
    to make CPU runs repeatable and not enough for GPU ones.

    Args:
        seed: Value applied to all four generators.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def masked_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Binary cross-entropy averaged over real timesteps only.

    Padded positions carry a label of 0.0, which is a legal outcome, so leaving them
    in would train the model on invented rounds. The mask zeroes their contribution
    and is also the divisor, so the result is a mean over real steps rather than over
    the padded rectangle.

    The average is per timestep, not per round. A 200-step round therefore pulls on
    the gradient about twice as hard as a 100-step one.

    Args:
        logits: `(B, T)` pre-sigmoid outputs from `SequenceModel`.
        targets: `(B, T)` labels, same shape as `logits`.
        mask: `(B, T)` boolean, True at real steps.

    Returns:
        Scalar loss. Undefined if `mask` is all False, which cannot happen for real
        data since every round has at least one step.
    """
    loss_tensor = nn.functional.binary_cross_entropy_with_logits(
        logits, targets, reduction="none"
    )
    mask = mask.to(dtype=torch.float32)
    masked_loss_tensor = loss_tensor * mask

    sum_loss = masked_loss_tensor.sum()
    mean_loss = sum_loss / mask.sum()
    return mean_loss


def prepare_fold(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> tuple[DataLoader, DataLoader, StandardScaler]:
    """Builds scaled train and validation loaders for one fold.

    The scaler is fitted on the training rows and only applied to the validation
    rows. Fitting it on both would leak the validation distribution into training,
    and it would do so quietly: nothing fails, the model just scores better than it
    deserves.

    Both frames are copied first, so the caller's `df` keeps its unscaled values.

    Args:
        df: Snapshot rows for the whole dataset.
        train_idx: Positional indices of the training rows, from
            `group_kfold_split`.
        val_idx: Positional indices of the validation rows.

    Returns:
        `(train_loader, eval_loader, scaler)`. The scaler is returned because
        inference has to reproduce exactly this transform; `seq/artifacts.py` saves
        it next to the weights.
    """
    df_train = df.iloc[train_idx].copy()
    df_val = df.iloc[val_idx].copy()

    scaler = StandardScaler()
    df_train[FEATURE_COLUMNS] = scaler.fit_transform(df_train[FEATURE_COLUMNS])
    df_val[FEATURE_COLUMNS] = scaler.transform(df_val[FEATURE_COLUMNS])

    seq_train = SequenceDataset(df_train)
    seq_val = SequenceDataset(df_val)

    train_loader = DataLoader(
        seq_train, batch_size=4, collate_fn=collate_fn, shuffle=True
    )
    eval_loader = DataLoader(
        seq_val, batch_size=4, collate_fn=collate_fn, shuffle=False
    )
    return train_loader, eval_loader, scaler


def train_model(
    train_loader: DataLoader,
    eval_loader: DataLoader,
    epochs: int,
    lr: float,
    hidden_size: int = 64,
    num_layers: int = 1,
) -> tuple[SequenceModel, list[dict]]:
    """Trains a `SequenceModel` for a fixed number of epochs.

    Runs the full `epochs` and returns whatever the last one produced. There is no
    early stopping and no best-checkpoint tracking, so a run whose validation loss
    turns upward keeps the overfitted weights.

    Per-epoch train and validation losses are printed and not returned, so there is
    no learning curve without reading stdout.

    Args:
        train_loader: Loader over a `SequenceDataset`, using `collate_fn`.
        eval_loader: The same over the validation fold.
        epochs: Number of passes over `train_loader`.
        lr: Adam learning rate.
        hidden_size: Width of the LSTM hidden state.
        num_layers: Depth of the LSTM.

    Returns:
        The trained model, left in `eval` mode because the validation pass runs last.
    """
    model = SequenceModel(
        input_size=len(FEATURE_COLUMNS), hidden_size=hidden_size, num_layers=num_layers
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []

    for epoch in range(epochs):
        model.train()
        train_losses = []

        for x_padded, y_padded, mask, t_list_tensor in train_loader:
            optimizer.zero_grad()
            logits = model(x_padded, t_list_tensor)
            loss = masked_bce_loss(logits, y_padded, mask)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        eval_losses = []
        with torch.no_grad():
            for x_eval, y_eval, mask_eval, t_list_eval in eval_loader:
                eval_logits = model(x_eval, t_list_eval)
                eval_loss = masked_bce_loss(eval_logits, y_eval, mask_eval)
                eval_losses.append(eval_loss.item())

        avg_train = sum(train_losses) / len(train_losses)
        avg_eval = sum(eval_losses) / len(eval_losses)

        logger.info(
            f"Epoch {epoch}: Mean loss = {avg_train}, Mean Eval Loss = {avg_eval}"
        )
        history.append({"epoch": epoch, "train_loss": avg_train, "eval_loss": avg_eval})
    return model, history


if __name__ == "__main__":
    set_seed(42)
    dataset_path = DATA_DIR / "dataset.parquet"
    snaps = pd.read_parquet(dataset_path)
    train_idx, val_idx = next(iter(group_kfold_split(snaps, n_splits=6)))
    train_loader, eval_loader, scaler = prepare_fold(snaps, train_idx, val_idx)
    model, history = train_model(train_loader, eval_loader, epochs=30, lr=1e-3)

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

    Padded steps carry a label of 0.0, a legal outcome, so leaving them in would
    train the model on invented rounds. The divisor is the number of real steps,
    which makes the average per timestep and not per round - a 200-step round pulls
    on the gradient about twice as hard as a 100-step one.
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

    The scaler is fitted on the training rows only. Fitting it on both would leak the
    validation distribution into training, and it would do so quietly: nothing fails,
    the model just scores better than it deserves.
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
    """Trains for a fixed number of epochs.

    There is no early stopping and no best-checkpoint tracking, so a run whose
    validation loss turns upward keeps the overfitted weights.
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

"""Round sequences for the PyTorch training loop.

One round is one training sample: a variable-length run of snapshots with the round
outcome repeated at every step. `SequenceDataset` turns a snapshot frame into those
sequences, and `collate_fn` pads a batch of them to a common length and returns the
mask saying which positions are real.
"""

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

FEATURE_COLUMNS = [
    "players_alive_att",
    "players_alive_def",
    "eq_value_att",
    "eq_value_def",
    "pre_plant_time_left",
    "post_plant_time_left",
    "objective_planted",
    "r_sec",
]
"""The eight model inputs, in tensor order.

Order matters here in a way it does not for a tree model: this list is the column
axis of every feature tensor, so a fitted scaler and a saved checkpoint are both tied
to it. `winprob.seq.inference` refuses to run an artifact whose recorded feature list
does not match. `winprob.eval.run` keeps its own copy of the same set for the XGBoost
comparison, and nothing checks that the two agree.
"""


class SequenceDataset(Dataset):
    """One round per sample, shaped `(steps, features)`.

    Rows are sorted by `(id_game, id_round, r_step_idx)` before grouping, and that
    sort is what puts a round's steps in chronological order. Grouping alone would
    not do it: `groupby` sorts the group keys, not the rows inside a group.

    The label is a round-level outcome repeated at every step. That is the
    many-to-many framing: the model emits a win probability at every moment and each
    one is scored against the same final result.

    Expects an already scaled frame. `train.py` fits the scaler on the training fold
    before constructing this, and nothing here checks that it happened.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        """Groups a snapshot frame into one sample per round.

        Args:
            df: Snapshot rows; requires `id_game`, `id_round`, `r_step_idx`,
                `attackers_won` and every column in `FEATURE_COLUMNS`.
        """
        self.samples = []

        df_sorted = df.sort_values(by=["id_game", "id_round", "r_step_idx"])

        df_grouped = df_sorted.groupby(["id_game", "id_round"])

        for _, group in df_grouped:
            features = group[FEATURE_COLUMNS].astype(np.float32)
            attackers_won = group["attackers_won"].astype(np.float32)

            self.samples.append((features, attackers_won))

    def __len__(self) -> int:
        """Number of rounds in the dataset."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Returns one round as tensors.

        Returns:
            `(x, y, length)`. `x` is `(T, len(FEATURE_COLUMNS))`, `y` is `(T,)`
            carrying the same round outcome at every step, and `length` is `T`,
            which `collate_fn` needs to build the mask.
        """
        features, attackers_won = self.samples[idx]
        features = features.to_numpy()
        attackers_won = attackers_won.to_numpy()

        x_tensor = torch.tensor(features, dtype=torch.float32)
        y_tensor = torch.tensor(attackers_won, dtype=torch.float32)

        return x_tensor, y_tensor, len(x_tensor)


def collate_fn(
    batch: list[tuple[torch.Tensor, torch.Tensor, int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pads a batch of rounds to a common length and builds the validity mask.

    Padding is 0.0 for features and for labels. Zero is a legal label, so padded
    positions look exactly like real steps where the defenders won: the loss has to
    be masked, or the model trains on invented outcomes. `train.masked_bce_loss` is
    what does that.

    The mask is only needed for the loss. `SequenceModel` packs the batch with
    `pack_padded_sequence` before the LSTM sees it, so no padded step ever enters
    the recurrence.

    Args:
        batch: Items as returned by `SequenceDataset.__getitem__`.

    Returns:
        `(x_padded, y_padded, mask, lengths)` with shapes `(B, T_max, F)`,
        `(B, T_max)`, `(B, T_max)` and `(B,)`. `mask` is True at real steps.
    """
    x_list, y_list, t_list = zip(*batch)  # noqa: B905

    t_list_tensor = torch.tensor(t_list, dtype=torch.long)

    max_size = torch.max(t_list_tensor).item()

    x_padded = pad_sequence(list(x_list), batch_first=True)
    y_padded = pad_sequence(list(y_list), batch_first=True)

    horizontal_positions = torch.arange(max_size, device=t_list_tensor.device)

    length_cols = t_list_tensor.unsqueeze(1)

    mask = horizontal_positions < length_cols

    return x_padded, y_padded, mask, t_list_tensor

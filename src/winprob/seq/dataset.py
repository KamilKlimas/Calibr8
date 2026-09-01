import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from winprob.core.state import FEATURE_COLUMNS


class SequenceDataset(Dataset):
    """One item is one whole round: (features, labels, length)."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.samples = []

        df_sorted = df.sort_values(by=["id_game", "id_round", "r_step_idx"])

        df_grouped = df_sorted.groupby(["id_game", "id_round"])

        for _, group in df_grouped:
            features = group[FEATURE_COLUMNS].astype(np.float32)
            attackers_won = group["attackers_won"].astype(np.float32)

            self.samples.append((features, attackers_won))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        features, attackers_won = self.samples[idx]
        features = features.to_numpy()
        attackers_won = attackers_won.to_numpy()

        x_tensor = torch.tensor(features, dtype=torch.float32)
        y_tensor = torch.tensor(attackers_won, dtype=torch.float32)

        return x_tensor, y_tensor, len(x_tensor)


def collate_fn(
    batch: list[tuple[torch.Tensor, torch.Tensor, int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pads a batch of rounds to the longest one and returns a mask alongside.

    Padded steps get a label of 0.0, which is a legal outcome rather than an obvious
    sentinel. That is why the mask is load-bearing: drop it and the model trains on
    rounds that never happened.
    """
    x_list, y_list, t_list = zip(*batch, strict=True)

    t_list_tensor = torch.tensor(t_list, dtype=torch.long)

    max_size = torch.max(t_list_tensor).item()

    x_padded = pad_sequence(list(x_list), batch_first=True)
    y_padded = pad_sequence(list(y_list), batch_first=True)

    horizontal_positions = torch.arange(max_size, device=t_list_tensor.device)

    length_cols = t_list_tensor.unsqueeze(1)

    mask = horizontal_positions < length_cols

    return x_padded, y_padded, mask, t_list_tensor

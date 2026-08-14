import numpy as np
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
    "r_step_idx",
]


class SequenceDataset(Dataset):
    def __init__(self, df):
        self.samples = []

        df_sorted = df.sort_values(by=["id_game", "id_round", "r_step_idx"])

        df_grouped = df_sorted.groupby(["id_game", "id_round"])

        for _, group in df_grouped:
            features = group[FEATURE_COLUMNS].astype(np.float32)
            attackers_won = group["attackers_won"].astype(np.float32)

            self.samples.append((features, attackers_won))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        features, attackers_won = self.samples[idx]
        features = features.to_numpy()
        attackers_won = attackers_won.to_numpy()

        x_tensor = torch.tensor(features, dtype=torch.float32)
        y_tensor = torch.tensor(attackers_won, dtype=torch.float32)

        return x_tensor, y_tensor, len(x_tensor)


def collate_fn(batch):
    x_list, y_list, t_list = zip(*batch)  # noqa: B905

    t_list_tensor = torch.tensor(t_list, dtype=torch.long)

    max_size = torch.max(t_list_tensor).item()

    x_padded = pad_sequence(x_list, batch_first=True)
    y_padded = pad_sequence(y_list, batch_first=True)

    horizontal_positions = torch.arange(max_size, device=t_list_tensor.device)

    lenght_cols = t_list_tensor.unsqueeze(1)

    mask = horizontal_positions < lenght_cols

    return x_padded, y_padded, mask, t_list_tensor

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from winprob.eval.splits import group_kfold_split
from winprob.seq.dataset import FEATURE_COLUMNS, SequenceDataset, collate_fn
from winprob.seq.model import SequenceModel


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def masked_bce_loss(logits, targets, mask):
    loss_tensor = nn.BCEWithLogitsLoss(reduction="none")(logits, targets)
    mask = mask.to(dtype=torch.float32)
    masked_loss_tensor = loss_tensor * mask

    sum_loss = masked_loss_tensor.sum()
    mean_loss = sum_loss / mask.sum()
    return mean_loss


def prepare_fold(df, train_idx, val_idx):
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


def train_model(train_loader, eval_loader, epochs, lr):
    model = SequenceModel(input_size=len(FEATURE_COLUMNS), hidden_size=64, num_layers=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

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

        print(f"Epoch {epoch}: Mean loss = {avg_train}, Mean Eval Loss = {avg_eval}")
    return model


if __name__ == "__main__":
    set_seed(42)
    snaps = pd.read_parquet(
        Path(r"C:\Users\kamil\Desktop\WakacjeProjekt\data\dataset.parquet")
    )
    train_idx, val_idx = next(iter(group_kfold_split(snaps, n_splits=5)))
    train_loader, eval_loader, scaler = prepare_fold(snaps, train_idx, val_idx)
    model = train_model(train_loader, eval_loader, epochs=30, lr=1e-3)

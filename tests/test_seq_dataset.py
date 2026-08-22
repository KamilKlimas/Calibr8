import torch
from torch.utils.data import DataLoader

from winprob.core.state import FEATURE_COLUMNS
from winprob.seq.dataset import SequenceDataset, collate_fn
from winprob.seq.model import SequenceModel


def test_seq_dataset(dataset_df):
    dataset = SequenceDataset(dataset_df)

    uniqe_pairs = dataset_df.groupby(["id_game", "id_round"]).ngroups
    assert uniqe_pairs == len(dataset)

    x, y, t = dataset[0]

    assert x.shape[1] == len(FEATURE_COLUMNS)
    assert x.shape[0] == y.shape[0] == t

    total_snaps = sum(item[2] for item in dataset)
    assert total_snaps == len(dataset_df)

    for i in range(len(dataset)):
        _, y, _ = dataset[i]
        assert (y == y[0]).all(), f"round {i}: mixed target {y.unique().tolist()}"


def test_collate_fn(dataset_df):
    dataset = SequenceDataset(dataset_df)

    loader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn)

    first_batch = next(iter(loader))

    x_padded, y_padded, mask, t_list_tensor = first_batch

    max_size = torch.max(t_list_tensor).item()

    assert (
        x_padded.shape[0]
        == y_padded.shape[0]
        == mask.shape[0]
        == t_list_tensor.shape[0]
    )

    assert x_padded.shape[2] == len(FEATURE_COLUMNS)

    assert x_padded.shape[1] == y_padded.shape[1] == mask.shape[1] == max_size

    assert t_list_tensor.max().item() == max_size
    assert mask.sum() == t_list_tensor.sum().item()


def test_model(dataset_df):
    dataset = SequenceDataset(dataset_df)

    loader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn)
    first_batch = next(iter(loader))
    x_padded, y_padded, mask, t_list_tensor = first_batch

    model = SequenceModel(input_size=len(FEATURE_COLUMNS), hidden_size=64, num_layers=1)
    logits = model(x_padded, t_list_tensor)

    print(logits)

    assert logits.shape == y_padded.shape
    assert logits.shape == mask.shape

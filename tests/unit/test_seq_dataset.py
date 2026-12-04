import pandas as pd
import torch

from tests.support.canonical import snapshot
from winprob.core.state import FEATURE_COLUMNS
from winprob.seq.dataset import SequenceDataset, collate_fn

R_SEC = FEATURE_COLUMNS.index("r_sec")


def corpus_frame(rounds: dict[tuple[int, int], tuple[int, bool]]) -> pd.DataFrame:
    rows = [
        snapshot(
            match_id=game_id,
            game_id=game_id,
            id_round=id_round,
            r_step_idx=step,
            attackers_won=won,
        ).model_dump()
        for (game_id, id_round), (length, won) in rounds.items()
        for step in range(length)
    ]
    return pd.DataFrame(rows)


def test_every_round_of_every_game_is_one_item():
    df = corpus_frame({(1, 1): (3, True), (1, 2): (2, False), (2, 1): (4, True)})

    dataset = SequenceDataset(df)

    assert len(dataset) == 3


def test_sequence_lengths_sum_to_the_row_count():
    df = corpus_frame({(1, 1): (3, True), (1, 2): (2, False), (2, 1): (4, True)})

    dataset = SequenceDataset(df)

    assert sum(dataset[i][2] for i in range(len(dataset))) == len(df)


def test_shuffled_rows_come_back_in_step_order():
    df = corpus_frame({(1, 1): (5, True)}).sample(frac=1, random_state=0)

    x, _, _ = SequenceDataset(df)[0]

    assert x[:, R_SEC].tolist() == [0, 1, 2, 3, 4]


def test_features_follow_the_feature_contract_and_hold_no_ids():
    df = corpus_frame({(7, 3): (2, True)})

    x, _, _ = SequenceDataset(df)[0]

    assert x.shape == (2, len(FEATURE_COLUMNS))
    assert not {"id_match", "id_game", "id_round", "r_step_idx"} & set(FEATURE_COLUMNS)


def test_every_step_of_a_round_carries_the_round_label():
    df = corpus_frame({(1, 1): (3, True), (1, 2): (3, False)})

    dataset = SequenceDataset(df)

    assert dataset[0][1].tolist() == [1.0, 1.0, 1.0]
    assert dataset[1][1].tolist() == [0.0, 0.0, 0.0]


def test_collate_pads_to_the_longest_round_and_masks_only_real_steps():
    df = corpus_frame({(1, 1): (2, True), (1, 2): (4, True)})
    dataset = SequenceDataset(df)

    x, y, mask, lengths = collate_fn([dataset[0], dataset[1]])

    assert x.shape == (2, 4, len(FEATURE_COLUMNS))
    assert lengths.tolist() == [2, 4]
    assert mask.tolist() == [[True, True, False, False], [True, True, True, True]]
    assert y[0, 2:].tolist() == [0.0, 0.0]
    assert torch.equal(mask.sum(dim=1), lengths)

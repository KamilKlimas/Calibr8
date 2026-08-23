"""The sequential win-probability model.

One unidirectional LSTM with a linear head, emitting a logit per timestep. That is
the whole architecture on purpose: the substance of this project is the data
contract and the attribution built on the curve, not the network.
"""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from winprob.core.state import FEATURE_COLUMNS


class SequenceModel(nn.Module):
    """Unidirectional LSTM producing one win-probability logit per step.

    `bidirectional=False` is load-bearing, not a leftover default. A backward pass
    would let every step see how the round ended, the curve would stop being a
    prediction, and every WPA number taken from it would be an artifact of already
    knowing the answer. `tests/test_causality.py` asserts that rather than trusting
    it.

    `forward` returns logits, not probabilities. Keeping them pre-sigmoid is what
    lets `seq/calibrate.py` fit a temperature on them afterwards.
    """

    def __init__(
        self,
        input_size: int = len(FEATURE_COLUMNS),
        hidden_size: int = 64,
        num_layers: int = 1,
    ) -> None:
        """Builds the LSTM and its output head.

        Args:
            input_size: Features per step. Has to equal `len(FEATURE_COLUMNS)`; the
                default repeats that count by hand and nothing in the project relies
                on it, since `train.py` and `artifacts.py` both pass it explicitly.
            hidden_size: LSTM hidden width.
            num_layers: Stacked LSTM layers.
        """
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
        )

        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Runs a padded batch through the LSTM and the head.

        Packing keeps padded steps out of the recurrence entirely, so a round's
        outputs never depend on how long the other rounds in its batch happen to be.
        `enforce_sorted=False` lets the batch arrive in any order, with torch sorting
        internally and restoring the original order on the way out. `lengths` is
        moved to CPU because `pack_padded_sequence` requires it there.

        The LSTM's final hidden and cell states are discarded, so nothing carries
        over between batches and every round is scored independently.

        Args:
            x: `(B, T_max, input_size)`, padded, as produced by `collate_fn`.
            lengths: `(B,)`, the real length of each sequence.

        Returns:
            `(B, T_max)` logits, where `T_max` is `max(lengths)` and therefore
            matches the shapes `collate_fn` produced. Padded positions carry the
            head's bias rather than anything meaningful, so the caller masks them.
            Apply a sigmoid to get probabilities.
        """
        packed_input = pack_padded_sequence(
            x,
            lengths.cpu().type(torch.int64),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, *_ = self.lstm(packed_input)
        output_tensor, _ = pad_packed_sequence(packed_output, batch_first=True)

        logits = self.head(output_tensor).squeeze(-1)
        return logits

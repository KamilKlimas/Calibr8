import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class SequenceModel(nn.Module):
    def __init__(self, input_size=8, hidden_size=64, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
        )

        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x, lengths):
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

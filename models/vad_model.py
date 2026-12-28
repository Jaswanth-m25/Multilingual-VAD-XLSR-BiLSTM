import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BiLSTMVAD(nn.Module):
    def __init__(
        self,
        input_dim=1024,
        hidden_dim=128,
        num_layers=2,
        num_classes=2,
        dropout=0.3
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.classifier = nn.Linear(
            hidden_dim * 2,
            num_classes
        )

    def forward(self, x, lengths):
        """
        x:
            (batch, time, 1024)

        lengths:
            (batch,)
            Actual number of time steps for each recording.
        """

        packed = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        packed_output, _ = self.lstm(packed)

        lstm_output, _ = pad_packed_sequence(
            packed_output,
            batch_first=True
        )

        logits = self.classifier(lstm_output)

        return logits


if __name__ == "__main__":

    model = BiLSTMVAD()

    dummy_input = torch.randn(
        2,
        100,
        1024
    )

    lengths = torch.tensor([100, 70])

    output = model(
        dummy_input,
        lengths
    )

    print("Input shape :", dummy_input.shape)
    print("Output shape:", output.shape)
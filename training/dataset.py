from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader


class VADDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = Path(root_dir)

        self.files = sorted(
            self.root_dir.rglob("*.npz")
        )

        if len(self.files) == 0:
            raise RuntimeError(
                f"No .npz files found in {self.root_dir}"
            )

        print(
            f"Loaded {len(self.files)} feature files "
            f"from {self.root_dir}"
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):

        file_path = self.files[index]

        data = np.load(file_path)

        features = data["features"]
        labels = data["labels"]

        features = torch.tensor(
            features,
            dtype=torch.float32
        )

        labels = torch.tensor(
            labels,
            dtype=torch.long
        )

        return features, labels


def collate_fn(batch):
    """
    Pads variable-length sequences in a batch.

    Returns:
        features: (batch, max_time, 1024)
        labels:   (batch, max_time)
        mask:     (batch, max_time)
    """

    features, labels = zip(*batch)

    lengths = torch.tensor(
        [x.shape[0] for x in features],
        dtype=torch.long
    )

    padded_features = pad_sequence(
        features,
        batch_first=True,
        padding_value=0.0
    )

    padded_labels = pad_sequence(
        labels,
        batch_first=True,
        padding_value=-100
    )

    max_length = padded_features.shape[1]

    mask = (
        torch.arange(max_length)
        .unsqueeze(0)
        < lengths.unsqueeze(1)
    )

    return (
        padded_features,
        padded_labels,
        mask
    )


def create_dataloader(
    root_dir,
    batch_size=4,
    shuffle=False
):
    dataset = VADDataset(root_dir)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn
    )

    return loader


if __name__ == "__main__":

    loader = create_dataloader(
        "features/train",
        batch_size=4,
        shuffle=True
    )

    features, labels, mask = next(iter(loader))

    print("\nBatch test")
    print("----------")

    print(
        "Features shape:",
        features.shape
    )

    print(
        "Labels shape:",
        labels.shape
    )

    print(
        "Mask shape:",
        mask.shape
    )

    print(
        "Valid time steps:",
        mask.sum().item()
    )

    print(
        "Unique labels:",
        torch.unique(
            labels[labels != -100]
        )
    )
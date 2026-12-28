from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader


class CombinedVADDataset(Dataset):
    def __init__(self, root_dirs):
        self.files = []

        for root_dir in root_dirs:
            root = Path(root_dir)

            files = sorted(
                root.rglob("*.npz")
            )

            self.files.extend(files)

        if not self.files:
            raise RuntimeError(
                f"No feature files found in {root_dirs}"
            )

        print(
            f"Loaded {len(self.files)} feature files"
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):

        file_path = self.files[index]

        data = np.load(file_path)

        features = torch.tensor(
            data["features"],
            dtype=torch.float32
        )

        labels = torch.tensor(
            data["labels"],
            dtype=torch.long
        )

        return features, labels


def collate_fn(batch):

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
        torch.arange(max_length).unsqueeze(0)
        < lengths.unsqueeze(1)
    )

    return (
        padded_features,
        padded_labels,
        mask
    )


def create_combined_dataloader(
    root_dirs,
    batch_size=4,
    shuffle=False
):

    dataset = CombinedVADDataset(
        root_dirs
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn
    )
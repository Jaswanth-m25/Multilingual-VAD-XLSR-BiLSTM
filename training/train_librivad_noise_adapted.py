from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW

from models.vad_model import BiLSTMVAD
from training.mixed_dataset import create_combined_dataloader
from training.dataset import create_dataloader

CLEAN_TRAIN_DIR = "features_full/train"
NOISY_TRAIN_DIR = "features_librivad/train"
NOISY_VAL_DIR = "features_librivad/validation"

BASE_CHECKPOINT = (
    "models/checkpoints/"
    "multilingual_vad__full_best.pt"
)
OUTPUT_CHECKPOINT = (
    "models/checkpoints/"
    "multilingual_vad_librivad_noise_best.pt"
)

BATCH_SIZE = 4
EPOCHS = 10

# Smaller learning rate because we are
# adapting an already-trained model.
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def calculate_class_weights(root_dirs):

    speech = 0
    non_speech = 0

    for root_dir in root_dirs:

        for file_path in Path(root_dir).rglob("*.npz"):

            data = np.load(file_path)

            labels = data["labels"]

            speech += int(
                np.sum(labels == 1)
            )

            non_speech += int(
                np.sum(labels == 0)
            )

    total = speech + non_speech

    weight_non_speech = (
        total / (2 * non_speech)
    )

    weight_speech = (
        total / (2 * speech)
    )

    return torch.tensor(
        [
            weight_non_speech,
            weight_speech
        ],
        dtype=torch.float32
    )


def calculate_metrics(logits, labels):

    predictions = torch.argmax(
        logits,
        dim=-1
    )

    valid = labels != -100

    predictions = predictions[valid]
    labels = labels[valid]

    accuracy = (
        (predictions == labels)
        .float()
        .mean()
        .item()
    )

    tp = (
        ((predictions == 1) & (labels == 1))
        .sum()
        .item()
    )

    fp = (
        ((predictions == 1) & (labels == 0))
        .sum()
        .item()
    )

    fn = (
        ((predictions == 0) & (labels == 1))
        .sum()
        .item()
    )

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall /
        (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return accuracy, precision, recall, f1


def run_epoch(
    model,
    loader,
    criterion,
    optimizer=None
):

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0

    all_logits = []
    all_labels = []

    for features, labels, mask in loader:

        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        lengths = mask.sum(
            dim=1
        ).long()

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            logits = model(
                features,
                lengths
            )

            loss = criterion(
                logits.reshape(-1, 2),
                labels.reshape(-1)
            )

            if training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0
                )

                optimizer.step()

        total_loss += (
            loss.item() * features.size(0)
        )

        valid = labels != -100

        valid_logits = (
            logits.detach()
            .cpu()[valid.cpu()]
        )

        valid_labels = (
            labels.detach()
            .cpu()[valid.cpu()]
        )

        all_logits.append(valid_logits)
        all_labels.append(valid_labels)

    avg_loss = (
        total_loss /
        len(loader.dataset)
    )

    all_logits = torch.cat(
        all_logits,
        dim=0
    )

    all_labels = torch.cat(
        all_labels,
        dim=0
    )

    metrics = calculate_metrics(
        all_logits,
        all_labels
    )

    return avg_loss, *metrics


def main():

    print("Device:", DEVICE)

    # --------------------------------
    # Training data
    # --------------------------------

    print("\nCreating mixed training loader...")

    train_loader = create_combined_dataloader(
        [
            CLEAN_TRAIN_DIR,
            NOISY_TRAIN_DIR
        ],
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    # --------------------------------
    # Noisy validation data
    # --------------------------------

    print(
        "\nCreating noisy validation loader..."
    )

    val_loader = create_dataloader(
        NOISY_VAL_DIR,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # --------------------------------
    # Class weights
    # --------------------------------

    class_weights = calculate_class_weights(
        [
            CLEAN_TRAIN_DIR,
            NOISY_TRAIN_DIR
        ]
    ).to(DEVICE)

    print(
        "\nClass weights:",
        class_weights.tolist()
    )

    # --------------------------------
    # Load clean multilingual model
    # --------------------------------

    print(
        "\nLoading clean multilingual model..."
    )

    model = BiLSTMVAD().to(DEVICE)

    checkpoint = torch.load(
        BASE_CHECKPOINT,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(
        "Loaded clean multilingual VAD weights."
    )

    # --------------------------------
    # Loss + optimizer
    # --------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        ignore_index=-100
    )

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    best_f1 = -1.0

    print("\nStarting noise adaptation...")
    print("=" * 60)

    for epoch in range(1, EPOCHS + 1):

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            criterion
        )

        (
            train_loss,
            train_acc,
            train_precision,
            train_recall,
            train_f1
        ) = train_metrics

        (
            val_loss,
            val_acc,
            val_precision,
            val_recall,
            val_f1
        ) = val_metrics

        print(
            f"\nEpoch {epoch}/{EPOCHS}"
        )

        print(
            f"Train | "
            f"Loss: {train_loss:.4f} | "
            f"Acc: {train_acc:.4f} | "
            f"P: {train_precision:.4f} | "
            f"R: {train_recall:.4f} | "
            f"F1: {train_f1:.4f}"
        )

        print(
            "Seen-noise Val | "
            f"Loss: {val_loss:.4f} | "
            f"Acc: {val_acc:.4f} | "
            f"P: {val_precision:.4f} | "
            f"R: {val_recall:.4f} | "
            f"F1: {val_f1:.4f}"
        )

        if val_f1 > best_f1:

            best_f1 = val_f1

            torch.save(
    {
        "model_state_dict": model.state_dict(),

        "best_seen_val_f1": best_f1,

        "base_checkpoint": BASE_CHECKPOINT,

        "snr_levels": [-5, 0, 5, 10, 15, 20],

        "noise_categories": [
            "Nature_noise",
            "Office_noise",
            "Public_noise",
            "Street_noise",
            "Transport_noise",
            "City_noise"
        ],

        "training_data": "clean_plus_seen_noise"
    },
    OUTPUT_CHECKPOINT
)

            print(
                "Saved best noise-adapted model →",
                OUTPUT_CHECKPOINT
            )

    print(
        "\nNoise adaptation completed."
    )

    print(
        f"Best noisy validation F1: "
        f"{best_f1:.4f}"
    )


if __name__ == "__main__":
    main()
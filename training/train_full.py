from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW

from models.vad_model import BiLSTMVAD
from training.dataset import create_dataloader



TRAIN_DIR = "features_full/train"
VAL_DIR = "features_full/validation"

BATCH_SIZE = 4
EPOCHS = 15
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

CHECKPOINT_DIR = Path("models/checkpoints")
CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def calculate_class_weights(root_dir):
    speech = 0
    non_speech = 0

    for file_path in Path(root_dir).rglob("*.npz"):

        data = np.load(file_path)

        labels = data["labels"]

        speech += int(np.sum(labels == 1))
        non_speech += int(np.sum(labels == 0))

    total = speech + non_speech

    # Inverse-frequency style weights
    weight_non_speech = total / (2 * non_speech)
    weight_speech = total / (2 * speech)

    weights = torch.tensor(
        [
            weight_non_speech,
            weight_speech
        ],
        dtype=torch.float32
    )

    print("\nTraining class distribution")
    print("---------------------------")
    print("Non-speech frames:", non_speech)
    print("Speech frames    :", speech)
    print(
        "Speech percentage:",
        f"{100 * speech / total:.2f}%"
    )

    print("\nLoss weights")
    print("------------")
    print("Non-speech:", weight_non_speech)
    print("Speech    :", weight_speech)

    return weights


def calculate_metrics(logits, labels):
    predictions = torch.argmax(
        logits,
        dim=-1
    )

    valid = labels != -100

    predictions = predictions[valid]
    labels = labels[valid]

    correct = (
        predictions == labels
    ).sum().item()

    total = labels.numel()

    accuracy = (
        correct / total
        if total > 0
        else 0.0
    )

    # Binary metrics for Speech class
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
        if (tp + fp) > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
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

        # Remove padded positions before collecting metrics
        valid = labels != -100

        valid_logits = logits.detach().cpu()[valid.cpu()]
        valid_labels = labels.detach().cpu()[valid.cpu()]

        all_logits.append(valid_logits)
        all_labels.append(valid_labels)

    avg_loss = (
        total_loss / len(loader.dataset)
    )

    all_logits = torch.cat(
        all_logits,
        dim=0
    )

    all_labels = torch.cat(
        all_labels,
        dim=0
    )

    accuracy, precision, recall, f1 = calculate_metrics(
        all_logits,
        all_labels
    )

    return (
        avg_loss,
        accuracy,
        precision,
        recall,
        f1
    )


def main():

    print("Device:", DEVICE)

    print("\nCreating data loaders...")

    train_loader = create_dataloader(
        TRAIN_DIR,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = create_dataloader(
        VAL_DIR,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    class_weights = calculate_class_weights(
        TRAIN_DIR
    ).to(DEVICE)

    model = BiLSTMVAD().to(DEVICE)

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

    print("\nStarting training...")
    print("====================")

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
            f"Precision: {train_precision:.4f} | "
            f"Recall: {train_recall:.4f} | "
            f"F1: {train_f1:.4f}"
        )

        print(
            f"Val   | "
            f"Loss: {val_loss:.4f} | "
            f"Acc: {val_acc:.4f} | "
            f"Precision: {val_precision:.4f} | "
            f"Recall: {val_recall:.4f} | "
            f"F1: {val_f1:.4f}"
        )

        if val_f1 > best_f1:

            best_f1 = val_f1

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "best_val_f1": best_f1,
                "input_dim": 1024,
                "hidden_dim": 128,
                "num_layers": 2,
                "num_classes": 2
            }

            checkpoint_path = (
                CHECKPOINT_DIR
                / "multilingual_vad__full_best.pt"
            )

            torch.save(
                checkpoint,
                checkpoint_path
            )

            print(
                f"Saved best model → "
                f"{checkpoint_path}"
            )

    print("\nTraining completed.")
    print(
        f"Best validation F1: "
        f"{best_f1:.4f}"
    )


if __name__ == "__main__":
    main()
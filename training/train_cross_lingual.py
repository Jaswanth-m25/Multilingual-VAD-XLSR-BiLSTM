
from pathlib import Path
import argparse
import random

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW

from models.vad_model import BiLSTMVAD
from training.dataset import create_dataloader


BATCH_SIZE = 4
EPOCHS = 15
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

FEATURE_ROOT = Path("features_full")
CHECKPOINT_DIR = Path("models/checkpoints/cross_lingual")

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calculate_class_weights(root_dir):
    speech = 0
    non_speech = 0

    for file_path in Path(root_dir).rglob("*.npz"):
        with np.load(file_path) as data:
            labels = data["labels"]

        speech += int(np.sum(labels == 1))
        non_speech += int(np.sum(labels == 0))

    if speech == 0 or non_speech == 0:
        raise ValueError(
            "Both speech and non-speech labels must exist "
            "in the source training data."
        )

    total = speech + non_speech

    weights = torch.tensor(
        [
            total / (2 * non_speech),
            total / (2 * speech)
        ],
        dtype=torch.float32
    )

    print("\nSource training class distribution")
    print("----------------------------------")
    print("Non-speech:", non_speech)
    print("Speech    :", speech)
    print("Speech percentage:", f"{100 * speech / total:.2f}%")
    print("Class weights:", weights.tolist())

    return weights


def calculate_metrics(logits, labels):
    predictions = torch.argmax(logits, dim=-1)

    valid = labels != -100
    predictions = predictions[valid]
    labels = labels[valid]

    tp = ((predictions == 1) & (labels == 1)).sum().item()
    fp = ((predictions == 1) & (labels == 0)).sum().item()
    fn = ((predictions == 0) & (labels == 1)).sum().item()

    total = labels.numel()
    correct = (predictions == labels).sum().item()

    accuracy = correct / total if total else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return accuracy, precision, recall, f1


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None

    model.train() if training else model.eval()

    total_loss = 0.0
    all_logits = []
    all_labels = []

    for features, labels, mask in loader:
        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        lengths = mask.sum(dim=1).long()

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            logits = model(features, lengths)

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

        total_loss += loss.item() * features.size(0)

        valid = labels != -100

        all_logits.append(
            logits.detach().cpu()[valid.cpu()]
        )
        all_labels.append(
            labels.detach().cpu()[valid.cpu()]
        )

    avg_loss = total_loss / len(loader.dataset)

    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    metrics = calculate_metrics(all_logits, all_labels)

    return avg_loss, *metrics


def main():
    parser = argparse.ArgumentParser(
        description="Zero-shot cross-lingual VAD training"
    )

    parser.add_argument(
        "--source",
        required=True,
        choices=["english", "french", "german", "spanish"]
    )

    parser.add_argument(
        "--target",
        required=True,
        choices=["english", "french", "german", "spanish"]
    )

    args = parser.parse_args()

    source = args.source
    target = args.target

    if source == target:
        raise ValueError(
            "Source and target must be different languages."
        )

    set_seed()

    train_dir = FEATURE_ROOT / "train" / source
    val_dir = FEATURE_ROOT / "validation" / source
    test_dir = FEATURE_ROOT / "test" / target

    for directory in [train_dir, val_dir, test_dir]:
        if not directory.exists():
            raise FileNotFoundError(
                f"Directory not found: {directory}"
            )

    print("Device:", DEVICE)
    print(f"\nCross-lingual experiment: {source} -> {target}")

    print("\nLoading source-language data...")
    train_loader = create_dataloader(
        str(train_dir),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = create_dataloader(
        str(val_dir),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print("\nLoading target-language test data...")
    test_loader = create_dataloader(
        str(test_dir),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    class_weights = calculate_class_weights(train_dir).to(DEVICE)

    # Fresh model: no multilingual VAD checkpoint is loaded.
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

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_path = (
        CHECKPOINT_DIR /
        f"{source}_to_{target}_best.pt"
    )

    best_f1 = -1.0
    best_state = None

    print("\nStarting source-language training...")
    print("====================================")

    for epoch in range(1, EPOCHS + 1):
        train_metrics = run_epoch(
            model, train_loader, criterion, optimizer
        )

        val_metrics = run_epoch(
            model, val_loader, criterion
        )

        train_loss, train_acc, train_p, train_r, train_f1 = train_metrics
        val_loss, val_acc, val_p, val_r, val_f1 = val_metrics

        print(f"\nEpoch {epoch}/{EPOCHS}")
        print(
            f"Train | Loss: {train_loss:.4f} | "
            f"Acc: {train_acc:.4f} | "
            f"Precision: {train_p:.4f} | "
            f"Recall: {train_r:.4f} | "
            f"F1: {train_f1:.4f}"
        )
        print(
            f"Val   | Loss: {val_loss:.4f} | "
            f"Acc: {val_acc:.4f} | "
            f"Precision: {val_p:.4f} | "
            f"Recall: {val_r:.4f} | "
            f"F1: {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            torch.save(
                {
                    "model_state_dict": best_state,
                    "source_language": source,
                    "target_language": target,
                    "best_val_f1": best_f1,
                    "input_dim": 1024,
                    "hidden_dim": 128,
                    "num_layers": 2,
                    "num_classes": 2
                },
                checkpoint_path
            )

            print("Saved best checkpoint:", checkpoint_path)

    print("\nSource-language training completed.")
    print(f"Best source validation F1: {best_f1:.4f}")

    # Restore the best source-validation model.
    model.load_state_dict(best_state)

    print(f"\nEvaluating directly on target language: {target}")
    print("==============================================")

    test_metrics = run_epoch(
        model,
        test_loader,
        criterion
    )

    test_loss, test_acc, test_p, test_r, test_f1 = test_metrics

    print("\nZERO-SHOT CROSS-LINGUAL RESULTS")
    print("--------------------------------")
    print(f"Source language : {source}")
    print(f"Target language : {target}")
    print(f"Test loss       : {test_loss:.4f}")
    print(f"Accuracy        : {test_acc:.4f}")
    print(f"Precision       : {test_p:.4f}")
    print(f"Recall          : {test_r:.4f}")
    print(f"F1-score        : {test_f1:.4f}")


if __name__ == "__main__":
    main()

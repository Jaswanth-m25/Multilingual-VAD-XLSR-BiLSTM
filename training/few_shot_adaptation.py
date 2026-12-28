
from pathlib import Path
import argparse
import random
import csv

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset
from torch.optim import AdamW

from models.vad_model import BiLSTMVAD
from training.dataset import VADDataset, collate_fn, create_dataloader
from training.train_cross_lingual import run_epoch


FRACTIONS = [0.05, 0.10, 0.25, 0.50, 1.00]

BATCH_SIZE = 4
EPOCHS = 10
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-4
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FEATURE_ROOT = Path("features_full")
CHECKPOINT_ROOT = Path("models/checkpoints")
CROSS_LINGUAL_DIR = CHECKPOINT_ROOT / "cross_lingual"
OUTPUT_DIR = CHECKPOINT_ROOT / "few_shot"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calculate_class_weights(files):
    speech = 0
    non_speech = 0

    for file_path in files:
        with np.load(file_path) as data:
            labels = data["labels"]

        speech += int(np.sum(labels == 1))
        non_speech += int(np.sum(labels == 0))

    if speech == 0 or non_speech == 0:
        raise ValueError(
            "Adaptation data must contain both classes."
        )

    total = speech + non_speech

    weights = torch.tensor(
        [
            total / (2 * non_speech),
            total / (2 * speech)
        ],
        dtype=torch.float32
    )

    print("\nAdaptation class distribution")
    print("Non-speech:", non_speech)
    print("Speech:", speech)
    print("Class weights:", weights.tolist())

    return weights


def save_results(results, path):
    if not results:
        return

    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)


def main():
    parser = argparse.ArgumentParser(
        description="Few-shot cross-lingual VAD adaptation"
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
        raise ValueError("Source and target must be different.")

    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    source_checkpoint_path = (
        CROSS_LINGUAL_DIR /
        f"{source}_to_{target}_best.pt"
    )

    if not source_checkpoint_path.exists():
        raise FileNotFoundError(
            f"Zero-shot checkpoint not found: "
            f"{source_checkpoint_path}"
        )

    print("Device:", DEVICE)
    print(f"\nFew-shot experiment: {source} -> {target}")

    source_checkpoint = torch.load(
        source_checkpoint_path,
        map_location=DEVICE
    )

    print(
        "Source checkpoint validation F1:",
        source_checkpoint["best_val_f1"]
    )

    # Target-language datasets
    target_train_dataset = VADDataset(
        FEATURE_ROOT / "train" / target
    )

    target_val_loader = create_dataloader(
        str(FEATURE_ROOT / "validation" / target),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    target_test_loader = create_dataloader(
        str(FEATURE_ROOT / "test" / target),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    total_files = len(target_train_dataset)

    print("Target training recordings:", total_files)

    # One shuffled ordering guarantees nested subsets.
    shuffled_indices = list(range(total_files))
    random.Random(SEED).shuffle(shuffled_indices)

    # Evaluate zero-shot baseline once, not once per fraction.
    baseline_model = BiLSTMVAD().to(DEVICE)
    baseline_model.load_state_dict(
        source_checkpoint["model_state_dict"]
    )

    # The loss weights affect loss, not argmax-based F1.
    # Use the full target training labels for this baseline loss.
    all_target_files = target_train_dataset.files
    baseline_weights = calculate_class_weights(
        all_target_files
    ).to(DEVICE)

    baseline_criterion = nn.CrossEntropyLoss(
        weight=baseline_weights,
        ignore_index=-100
    )

    print("\nEvaluating zero-shot baseline...")
    baseline_metrics = run_epoch(
        baseline_model,
        target_test_loader,
        baseline_criterion
    )

    baseline_f1 = baseline_metrics[4]

    print(f"Zero-shot target test F1: {baseline_f1 * 100:.2f}%")

    del baseline_model

    results = []

    for fraction in FRACTIONS:
        print("\n" + "=" * 65)
        print(f"Target adaptation data: {fraction * 100:.0f}%")
        print("=" * 65)

        selected_count = max(
            1,
            round(total_files * fraction)
        )

        indices = shuffled_indices[:selected_count]

        selected_files = [
            target_train_dataset.files[index]
            for index in indices
        ]

        print(
            f"Selected recordings: {selected_count}/{total_files}"
        )

        adaptation_subset = Subset(
            target_train_dataset,
            indices
        )

        adaptation_loader = DataLoader(
            adaptation_subset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            collate_fn=collate_fn
        )

        class_weights = calculate_class_weights(
            selected_files
        ).to(DEVICE)

        criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=-100
        )

        # Every percentage starts from the same zero-shot model.
        model = BiLSTMVAD().to(DEVICE)
        model.load_state_dict(
            source_checkpoint["model_state_dict"]
        )

        optimizer = AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY
        )

        best_val_f1 = -1.0
        best_state = None

        print("\nStarting fine-tuning...")

        for epoch in range(1, EPOCHS + 1):
            train_metrics = run_epoch(
                model,
                adaptation_loader,
                criterion,
                optimizer
            )

            val_metrics = run_epoch(
                model,
                target_val_loader,
                criterion
            )

            train_loss, train_f1 = (
                train_metrics[0],
                train_metrics[4]
            )

            val_loss, val_f1 = (
                val_metrics[0],
                val_metrics[4]
            )

            print(
                f"Epoch {epoch}/{EPOCHS} | "
                f"Train loss: {train_loss:.4f} | "
                f"Train F1: {train_f1:.4f} | "
                f"Val loss: {val_loss:.4f} | "
                f"Val F1: {val_f1:.4f}"
            )

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1

                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

        if best_state is None:
            raise RuntimeError("No best validation checkpoint produced.")

        # Restore best validation model before final test evaluation.
        model.load_state_dict(best_state)

        print("\nFinal evaluation on target test set...")

        test_metrics = run_epoch(
            model,
            target_test_loader,
            criterion
        )

        test_loss = test_metrics[0]
        test_accuracy = test_metrics[1]
        test_precision = test_metrics[2]
        test_recall = test_metrics[3]
        test_f1 = test_metrics[4]

        improvement = (test_f1 - baseline_f1) * 100

        checkpoint_path = (
            OUTPUT_DIR /
            f"{source}_to_{target}_{int(fraction * 100)}pct.pt"
        )

        torch.save(
            {
                "model_state_dict": best_state,
                "source_language": source,
                "target_language": target,
                "target_fraction": fraction,
                "target_recordings": selected_count,
                "best_target_val_f1": best_val_f1,
                "test_f1": test_f1
            },
            checkpoint_path
        )

        row = {
            "source": source,
            "target": target,
            "target_data_percentage": int(fraction * 100),
            "target_recordings": selected_count,
            "zero_shot_f1": baseline_f1 * 100,
            "few_shot_f1": test_f1 * 100,
            "improvement_pp": improvement,
            "test_accuracy": test_accuracy * 100,
            "test_precision": test_precision * 100,
            "test_recall": test_recall * 100,
            "best_validation_f1": best_val_f1 * 100,
            "test_loss": test_loss
        }

        results.append(row)

        results_path = (
            OUTPUT_DIR /
            f"{source}_to_{target}_few_shot_results.csv"
        )

        save_results(results, results_path)

        print("\nFEW-SHOT RESULTS")
        print("----------------")
        print(f"Data percentage : {fraction * 100:.0f}%")
        print(f"Recordings      : {selected_count}")
        print(f"Zero-shot F1    : {baseline_f1 * 100:.2f}%")
        print(f"Few-shot F1     : {test_f1 * 100:.2f}%")
        print(f"Improvement     : {improvement:+.2f} pp")
        print("Checkpoint      :", checkpoint_path)

        del model

    print("\nPAIR COMPLETED:", source, "->", target)
    print("Results:", results_path)


if __name__ == "__main__":
    main()

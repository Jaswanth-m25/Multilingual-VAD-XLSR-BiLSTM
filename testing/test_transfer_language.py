from pathlib import Path

import numpy as np
import torch

from models.vad_model import BiLSTMVAD
from training.dataset import create_dataloader


FEATURE_ROOT = Path("features_full")

TRANSFER_ROOT = Path(
    "models/checkpoints/transfer"
)

BATCH_SIZE = 4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def calculate_metrics(predictions, labels):

    predictions = np.asarray(predictions)
    labels = np.asarray(labels)

    accuracy = np.mean(
        predictions == labels
    )

    tp = np.sum(
        (predictions == 1) &
        (labels == 1)
    )

    tn = np.sum(
        (predictions == 0) &
        (labels == 0)
    )

    fp = np.sum(
        (predictions == 1) &
        (labels == 0)
    )

    fn = np.sum(
        (predictions == 0) &
        (labels == 1)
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

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def evaluate_model(model, test_dir):

    loader = create_dataloader(
        test_dir,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for features, labels, mask in loader:

            features = features.to(DEVICE)

            lengths = mask.sum(
                dim=1
            ).long()

            logits = model(
                features,
                lengths
            )

            predictions = torch.argmax(
                logits,
                dim=-1
            ).cpu()

            valid = labels != -100

            valid_predictions = (
                predictions[valid]
                .numpy()
            )

            valid_labels = (
                labels[valid]
                .numpy()
            )

            all_predictions.extend(
                valid_predictions.tolist()
            )

            all_labels.extend(
                valid_labels.tolist()
            )

    return calculate_metrics(
        all_predictions,
        all_labels
    )


def load_model(checkpoint_path):

    model = BiLSTMVAD().to(DEVICE)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model


def main():

    language = "english"

    test_dir = (
        FEATURE_ROOT
        / "test"
        / language
    )

    # ---------------------------------
    # Original multilingual model
    # ---------------------------------

    multilingual_checkpoint = (
        "models/checkpoints/"
        "multilingual_vad__full_best.pt"
    )

    print(
        "Loading multilingual model..."
    )

    multilingual_model = load_model(
        multilingual_checkpoint
    )

    multilingual_results = evaluate_model(
        multilingual_model,
        test_dir
    )

    # ---------------------------------
    # English transfer model
    # ---------------------------------

    transfer_checkpoint = (
        TRANSFER_ROOT
        / "english_transfer_best.pt"
    )

    print(
        "\nLoading English transfer model..."
    )

    transfer_model = load_model(
        transfer_checkpoint
    )

    transfer_results = evaluate_model(
        transfer_model,
        test_dir
    )

    # ---------------------------------
    # Results
    # ---------------------------------

    print("\n")
    print("=" * 70)
    print("ENGLISH TRANSFER LEARNING TEST")
    print("=" * 70)

    print(
        "\nMultilingual model:"
    )

    print(
        f"Accuracy  : "
        f"{multilingual_results['accuracy']:.4f}"
    )

    print(
        f"Precision : "
        f"{multilingual_results['precision']:.4f}"
    )

    print(
        f"Recall    : "
        f"{multilingual_results['recall']:.4f}"
    )

    print(
        f"F1        : "
        f"{multilingual_results['f1']:.4f}"
    )

    print(
        "\nEnglish transfer model:"
    )

    print(
        f"Accuracy  : "
        f"{transfer_results['accuracy']:.4f}"
    )

    print(
        f"Precision : "
        f"{transfer_results['precision']:.4f}"
    )

    print(
        f"Recall    : "
        f"{transfer_results['recall']:.4f}"
    )

    print(
        f"F1        : "
        f"{transfer_results['f1']:.4f}"
    )

    print("\nConfusion counts:")

    print(
        "Multilingual: "
        f"TP={multilingual_results['tp']} "
        f"TN={multilingual_results['tn']} "
        f"FP={multilingual_results['fp']} "
        f"FN={multilingual_results['fn']}"
    )

    print(
        "Transfer:    "
        f"TP={transfer_results['tp']} "
        f"TN={transfer_results['tn']} "
        f"FP={transfer_results['fp']} "
        f"FN={transfer_results['fn']}"
    )


if __name__ == "__main__":
    main()
from pathlib import Path

import torch
import numpy as np

from models.vad_model import BiLSTMVAD
from training.dataset import create_dataloader


TEST_DIR = "features/test"
CHECKPOINT = "models/checkpoints/multilingual_vad_best.pt"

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


def main():

    print("Device:", DEVICE)

    # -----------------------------------------
    # Load model
    # -----------------------------------------

    model = BiLSTMVAD().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(
        "Loaded best model."
    )

    # -----------------------------------------
    # Overall collections
    # -----------------------------------------

    all_predictions = []
    all_labels = []

    language_results = {}

    languages = [
        "english",
        "french",
        "german",
        "spanish",
    ]

    # -----------------------------------------
    # Test each language separately
    # -----------------------------------------

    for language in languages:

        language_dir = Path(
            TEST_DIR
        ) / language

        loader = create_dataloader(
            language_dir,
            batch_size=BATCH_SIZE,
            shuffle=False
        )

        predictions = []
        labels_list = []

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

                batch_predictions = (
                    torch.argmax(
                        logits,
                        dim=-1
                    )
                    .cpu()
                )

                valid = (
                    labels != -100
                )

                valid_predictions = (
                    batch_predictions[valid]
                    .numpy()
                )

                valid_labels = (
                    labels[valid]
                    .numpy()
                )

                predictions.extend(
                    valid_predictions.tolist()
                )

                labels_list.extend(
                    valid_labels.tolist()
                )

        metrics = calculate_metrics(
            predictions,
            labels_list
        )

        language_results[language] = metrics

        all_predictions.extend(
            predictions
        )

        all_labels.extend(
            labels_list
        )

    # -----------------------------------------
    # Overall results
    # -----------------------------------------

    overall = calculate_metrics(
        all_predictions,
        all_labels
    )

    print("\n")
    print("=" * 65)
    print("MULTILINGUAL VAD TEST RESULTS")
    print("=" * 65)

    print("\nOverall:")
    print(
        f"Accuracy  : {overall['accuracy']:.4f}"
    )
    print(
        f"Precision : {overall['precision']:.4f}"
    )
    print(
        f"Recall    : {overall['recall']:.4f}"
    )
    print(
        f"F1        : {overall['f1']:.4f}"
    )

    print("\nPer-language:")

    for language, metrics in language_results.items():

        print(
            f"\n{language.upper()}"
        )

        print(
            f"Accuracy  : {metrics['accuracy']:.4f}"
        )

        print(
            f"Precision : {metrics['precision']:.4f}"
        )

        print(
            f"Recall    : {metrics['recall']:.4f}"
        )

        print(
            f"F1        : {metrics['f1']:.4f}"
        )

        print(
            f"TP={metrics['tp']} "
            f"TN={metrics['tn']} "
            f"FP={metrics['fp']} "
            f"FN={metrics['fn']}"
        )


if __name__ == "__main__":
    main()
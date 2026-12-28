from pathlib import Path

import numpy as np
import torch

from models.vad_model import BiLSTMVAD
from training.dataset import create_dataloader


TEST_DIR = "features_noisy_5db/test"

CLEAN_CHECKPOINT = (
    "models/checkpoints/"
    "multilingual_vad__full_best.pt"
)

NOISE_CHECKPOINT = (
    "models/checkpoints/"
    "multilingual_vad_noise_5db_best.pt"
)

BATCH_SIZE = 4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

LANGUAGES = [
    "english",
    "french",
    "german",
    "spanish",
]


def calculate_metrics(predictions, labels):

    predictions = np.asarray(predictions)
    labels = np.asarray(labels)

    accuracy = np.mean(predictions == labels)

    tp = np.sum(
        (predictions == 1) & (labels == 1)
    )
    tn = np.sum(
        (predictions == 0) & (labels == 0)
    )
    fp = np.sum(
        (predictions == 1) & (labels == 0)
    )
    fn = np.sum(
        (predictions == 0) & (labels == 1)
    )

    precision = (
        tp / (tp + fp)
        if tp + fp > 0 else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0 else 0.0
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


def evaluate_model(model):

    all_predictions = []
    all_labels = []

    for language in LANGUAGES:

        test_dir = Path(TEST_DIR) / language

        loader = create_dataloader(
            test_dir,
            batch_size=BATCH_SIZE,
            shuffle=False
        )

        language_predictions = []
        language_labels = []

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

                preds = (
                    predictions[valid]
                    .numpy()
                )

                labs = (
                    labels[valid]
                    .numpy()
                )

                language_predictions.extend(
                    preds.tolist()
                )

                language_labels.extend(
                    labs.tolist()
                )

        metrics = calculate_metrics(
            language_predictions,
            language_labels
        )

        all_predictions.extend(
            language_predictions
        )

        all_labels.extend(
            language_labels
        )

        yield language, metrics

    overall = calculate_metrics(
        all_predictions,
        all_labels
    )

    yield "overall", overall


def main():

    print("Device:", DEVICE)

    print("\nLoading clean-trained model...")
    clean_model = load_model(
        CLEAN_CHECKPOINT
    )

    print("Loading noise-adapted model...")
    noise_model = load_model(
        NOISE_CHECKPOINT
    )

    clean_results = dict(
        evaluate_model(clean_model)
    )

    noise_results = dict(
        evaluate_model(noise_model)
    )

    print("\n" + "=" * 70)
    print("NOISE ADAPTATION TEST")
    print("=" * 70)

    print("\nOverall comparison:")

    clean = clean_results["overall"]
    noise = noise_results["overall"]

    print(
        f"Clean-trained model | "
        f"Accuracy: {clean['accuracy']:.4f} | "
        f"F1: {clean['f1']:.4f}"
    )

    print(
        f"Noise-adapted model | "
        f"Accuracy: {noise['accuracy']:.4f} | "
        f"F1: {noise['f1']:.4f}"
    )

    print(
        f"\nF1 improvement: "
        f"{(noise['f1'] - clean['f1']) * 100:.2f} "
        f"percentage points"
    )

    print("\nPer-language:")

    for language in LANGUAGES:

        clean = clean_results[language]
        noise = noise_results[language]

        print(f"\n{language.upper()}")

        print(
            f"Clean-trained F1 : "
            f"{clean['f1']:.4f}"
        )

        print(
            f"Noise-adapted F1 : "
            f"{noise['f1']:.4f}"
        )

        print(
            f"Change            : "
            f"{(noise['f1'] - clean['f1']) * 100:.2f} pp"
        )


if __name__ == "__main__":
    main()
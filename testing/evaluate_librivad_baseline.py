
import csv
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, Wav2Vec2Model

from models.vad_model import BiLSTMVAD


# ------------------------------------------
# Configuration
# ------------------------------------------

MODEL_NAME = "facebook/wav2vec2-xls-r-300m"

TEST_ROOT = Path("data_full_split/test")
OUTPUT_DIR = Path("results")

CHECKPOINT = (
    "models/checkpoints/"
    "multilingual_vad__full_best.pt"
)

SAMPLE_RATE = 16000
SNR_LEVELS = [-5, 0, 5, 10, 15, 20]

# Quick pipeline test: first 2 recordings per language.
# Later, set this to None for all 75 recordings per language.
LIMIT_PER_LANGUAGE = None

LANGUAGES = [
    "english",
    "french",
    "german",
    "spanish",
]

NOISE_CATEGORIES = [
    "Nature_noise",
    "Office_noise",
    "Public_noise",
    "Street_noise",
    "Transport_noise",
    "City_noise",
    "Babble_noise",
    "SSN_noise",
    "Domestic_noise",
]

SEEN_NOISES = {
    "Nature_noise",
    "Office_noise",
    "Public_noise",
    "Street_noise",
    "Transport_noise",
    "City_noise",
}

UNSEEN_NOISES = {
    "Babble_noise",
    "SSN_noise",
    "Domestic_noise",
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ------------------------------------------
# Signal processing helpers
# ------------------------------------------

def to_mono(audio):
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    return audio.astype(np.float32)


def rms(signal):
    signal = np.asarray(signal, dtype=np.float64)
    return np.sqrt(np.mean(signal ** 2) + 1e-12)


def get_noise_segment(noise, start, length):
    """Take a continuous noise segment, wrapping if necessary."""

    if len(noise) == 0:
        raise ValueError("Noise recording is empty.")

    indices = (
        start + np.arange(length, dtype=np.int64)
    ) % len(noise)

    segment = noise[indices]
    next_start = (start + length) % len(noise)

    return segment, next_start


def mix_speech_noise(speech, labels_10ms, noise, snr_db):
    """Mix at the requested SNR using speech-active RMS."""

    # Each original VAD label represents approximately 10 ms.
    active_samples = np.repeat(
        labels_10ms == 1,
        SAMPLE_RATE // 100
    )

    if len(active_samples) < len(speech):
        active_samples = np.pad(
            active_samples,
            (0, len(speech) - len(active_samples)),
            constant_values=False
        )
    else:
        active_samples = active_samples[:len(speech)]

    active_speech = speech[active_samples]

    if len(active_speech) == 0:
        raise ValueError("No speech-active samples found.")

    speech_rms = rms(active_speech)
    noise_rms = rms(noise)

    if speech_rms < 1e-8 or noise_rms < 1e-8:
        raise ValueError("Speech or noise is nearly silent.")

    scale = (
        speech_rms
        / (noise_rms * (10 ** (snr_db / 20.0)))
    )

    mixed = speech + noise * scale

    # A common scaling factor preserves the relative SNR.
    peak = float(np.max(np.abs(mixed)))

    if peak > 0.99:
        mixed = mixed * (0.99 / peak)

    return mixed.astype(np.float32)


def align_labels(original_labels, target_steps):
    """Align 10 ms labels to XLS-R's temporal resolution."""

    original_count = len(original_labels)

    if original_count == 0 or target_steps == 0:
        raise ValueError("Cannot align an empty label sequence.")

    aligned = np.zeros(target_steps, dtype=np.int64)

    for i in range(target_steps):
        start = int(np.floor(
            i * original_count / target_steps
        ))

        end = int(np.floor(
            (i + 1) * original_count / target_steps
        ))

        if end <= start:
            end = min(start + 1, original_count)

        aligned[i] = int(
            np.mean(original_labels[start:end]) >= 0.5
        )

    return aligned


# ------------------------------------------
# Metrics
# ------------------------------------------

def metrics_from_counts(tp, tn, fp, fn):
    total = tp + tn + fp + fn

    accuracy = (
        (tp + tn) / total
        if total else 0.0
    )

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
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


def add_prediction_counts(counts, predictions, labels):
    counts["tp"] += int(np.sum(
        (predictions == 1) & (labels == 1)
    ))
    counts["tn"] += int(np.sum(
        (predictions == 0) & (labels == 0)
    ))
    counts["fp"] += int(np.sum(
        (predictions == 1) & (labels == 0)
    ))
    counts["fn"] += int(np.sum(
        (predictions == 0) & (labels == 1)
    ))


# ------------------------------------------
# Main
# ------------------------------------------

def main():
    print("Device:", DEVICE)
    print("Loading XLS-R feature extractor...")

    feature_extractor = AutoFeatureExtractor.from_pretrained(
        MODEL_NAME
    )

    encoder = Wav2Vec2Model.from_pretrained(
        MODEL_NAME
    ).to(DEVICE)

    encoder.eval()

    print("Loading clean-trained multilingual VAD...")

    vad_model = BiLSTMVAD().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE
    )

    vad_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    vad_model.eval()

    print("Models loaded.")

    files_by_language = {}

    for language in LANGUAGES:
        files = sorted(
            (TEST_ROOT / language).glob("*.wav")
        )

        if LIMIT_PER_LANGUAGE is not None:
            files = files[:LIMIT_PER_LANGUAGE]

        if not files:
            raise FileNotFoundError(
                f"No test WAV files found for {language}"
            )

        files_by_language[language] = files

        print(f"{language}: {len(files)} recordings")

    condition_rows = []
    total_conditions = len(NOISE_CATEGORIES) * len(SNR_LEVELS)
    condition_index = 0

    for category in NOISE_CATEGORIES:
        noise_path = (
            Path(category) / f"{category}_test.wav"
        )

        print(f"\nLoading noise: {noise_path}")

        noise, noise_sr = sf.read(
            noise_path,
            dtype="float32"
        )

        noise = to_mono(noise)

        if noise_sr != SAMPLE_RATE:
            raise ValueError(
                f"{noise_path} has sample rate {noise_sr}"
            )

        if len(noise) == 0:
            raise ValueError(f"Empty noise: {noise_path}")

        for snr_db in SNR_LEVELS:
            condition_index += 1

            print(
                f"\n[{condition_index}/{total_conditions}] "
                f"{category} | SNR={snr_db} dB"
            )

            counts = {
                "tp": 0,
                "tn": 0,
                "fp": 0,
                "fn": 0,
            }

            recordings = 0

            # Reset the noise position for each SNR.
            noise_index = 0

            for language in LANGUAGES:
                for audio_path in files_by_language[language]:

                    label_path = audio_path.with_suffix(".npy")

                    if not label_path.exists():
                        raise FileNotFoundError(label_path)

                    speech, sr = sf.read(
                        audio_path,
                        dtype="float32"
                    )

                    speech = to_mono(speech)

                    if sr != SAMPLE_RATE:
                        raise ValueError(
                            f"Unexpected sample rate: {audio_path}"
                        )

                    labels_10ms = np.load(label_path)

                    noise_segment, noise_index = get_noise_segment(
                        noise,
                        noise_index,
                        len(speech)
                    )

                    mixed = mix_speech_noise(
                        speech,
                        labels_10ms,
                        noise_segment,
                        snr_db
                    )

                    inputs = feature_extractor(
                        mixed,
                        sampling_rate=SAMPLE_RATE,
                        return_tensors="pt"
                    )

                    with torch.inference_mode():
                        encoded = encoder(
                            input_values=inputs.input_values.to(DEVICE)
                        )

                        features = encoded.last_hidden_state

                        aligned_labels = align_labels(
                            labels_10ms,
                            features.shape[1]
                        )

                        length = torch.tensor(
                            [features.shape[1]],
                            dtype=torch.long
                        )

                        logits = vad_model(
                            features,
                            length
                        )

                        predictions = (
                            torch.argmax(logits, dim=-1)
                            .squeeze(0)
                            .cpu()
                            .numpy()
                        )

                    if len(predictions) != len(aligned_labels):
                        raise RuntimeError(
                            f"Prediction/label mismatch: {audio_path}"
                        )

                    add_prediction_counts(
                        counts,
                        predictions,
                        aligned_labels
                    )

                    recordings += 1

            metrics = metrics_from_counts(
                counts["tp"],
                counts["tn"],
                counts["fp"],
                counts["fn"]
            )

            group = (
                "Seen"
                if category in SEEN_NOISES
                else "Unseen"
            )

            row = {
                "noise_category": category,
                "group": group,
                "snr_db": snr_db,
                "recordings": recordings,
                **metrics,
            }

            condition_rows.append(row)

            print(
                f"F1={metrics['f1']:.4f} | "
                f"Accuracy={metrics['accuracy']:.4f} | "
                f"Recordings={recordings}"
            )

    # --------------------------------------
    # Save detailed 54-condition results
    # --------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    run_name = (
        "pilot"
        if LIMIT_PER_LANGUAGE is not None
        else "full"
    )

    detailed_path = (
        OUTPUT_DIR
        / f"librivad_baseline_{run_name}_by_condition.csv"
    )

    fields = [
        "noise_category",
        "group",
        "snr_db",
        "recordings",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "tp",
        "tn",
        "fp",
        "fn",
    ]

    with detailed_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(condition_rows)

    # --------------------------------------
    # Save paper-style F1 matrix
    # --------------------------------------

    matrix_rows = []

    for snr_db in SNR_LEVELS:
        snr_rows = {
            row["noise_category"]: row["f1"]
            for row in condition_rows
            if row["snr_db"] == snr_db
        }

        seen_values = [
            snr_rows[name] for name in SEEN_NOISES
            if name in snr_rows
        ]

        unseen_values = [
            snr_rows[name] for name in UNSEEN_NOISES
            if name in snr_rows
        ]

        all_values = list(snr_rows.values())

        matrix_row = {"snr_db": snr_db}
        matrix_row.update(snr_rows)

        matrix_row["seen_macro_f1"] = (
            float(np.mean(seen_values))
            if seen_values else ""
        )

        matrix_row["unseen_macro_f1"] = (
            float(np.mean(unseen_values))
            if unseen_values else ""
        )

        matrix_row["all_noise_macro_f1"] = (
            float(np.mean(all_values))
            if all_values else ""
        )

        matrix_rows.append(matrix_row)

    matrix_path = (
        OUTPUT_DIR
        / f"librivad_baseline_{run_name}_matrix.csv"
    )

    matrix_fields = [
        "snr_db",
        *NOISE_CATEGORIES,
        "seen_macro_f1",
        "unseen_macro_f1",
        "all_noise_macro_f1",
    ]

    with matrix_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=matrix_fields
        )
        writer.writeheader()
        writer.writerows(matrix_rows)

    print("\n" + "=" * 65)
    print("BASELINE EVALUATION COMPLETED")
    print("=" * 65)
    print("Detailed results:", detailed_path)
    print("F1 matrix:", matrix_path)
    print(
        "Important: this is a PILOT run."
        if LIMIT_PER_LANGUAGE is not None
        else "Evaluated the complete multilingual test set."
    )


if __name__ == "__main__":
    main()


import csv
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from transformers import AutoFeatureExtractor, Wav2Vec2Model
from models.vad_model import BiLSTMVAD


# ==================================================
# CONFIGURATION
# ==================================================

MODEL_NAME = "facebook/wav2vec2-xls-r-300m"

TEST_ROOT = Path("data_full_split/test")
OUTPUT_DIR = Path("results")

CLEAN_CHECKPOINT = (
    "models/checkpoints/"
    "multilingual_vad__full_best.pt"
)

ADAPTED_CHECKPOINT = (
    "models/checkpoints/"
    "multilingual_vad_librivad_noise_best.pt"
)

SAMPLE_RATE = 16000

SNR_LEVELS = [-5, 0, 5, 10, 15, 20]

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

DEVICE = torch.device("cpu")


# ==================================================
# AUDIO PROCESSING
# ==================================================

def to_mono(audio):

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    return audio.astype(np.float32)


def rms(signal):

    signal = np.asarray(signal, dtype=np.float64)

    return np.sqrt(
        np.mean(signal ** 2) + 1e-12
    )


def get_noise_segment(noise, start, length):

    if len(noise) == 0:
        raise ValueError("Noise recording is empty.")

    indices = (
        start + np.arange(length, dtype=np.int64)
    ) % len(noise)

    segment = noise[indices]

    next_start = (
        start + length
    ) % len(noise)

    return segment, next_start


def mix_speech_noise(
    speech,
    labels_10ms,
    noise,
    snr_db
):

    active_mask = np.repeat(
        labels_10ms == 1,
        SAMPLE_RATE // 100
    )

    active_mask = active_mask[:len(speech)]

    if len(active_mask) < len(speech):

        active_mask = np.pad(
            active_mask,
            (0, len(speech) - len(active_mask)),
            constant_values=False
        )

    active_speech = speech[active_mask]

    if len(active_speech) == 0:
        raise ValueError("No speech-active samples found.")

    speech_rms = rms(active_speech)
    noise_rms = rms(noise)

    if speech_rms < 1e-8 or noise_rms < 1e-8:
        raise ValueError("Speech or noise is nearly silent.")

    scale = (
        speech_rms /
        (noise_rms * (10 ** (snr_db / 20.0)))
    )

    mixed = speech + noise * scale

    peak = np.max(np.abs(mixed))

    if peak > 0.99:
        mixed = mixed * (0.99 / peak)

    return mixed.astype(np.float32)


def align_labels(original_labels, target_steps):

    original_count = len(original_labels)

    aligned = np.zeros(
        target_steps,
        dtype=np.int64
    )

    for i in range(target_steps):

        start = int(
            np.floor(
                i * original_count / target_steps
            )
        )

        end = int(
            np.floor(
                (i + 1) * original_count / target_steps
            )
        )

        if end <= start:
            end = start + 1

        aligned[i] = int(
            np.mean(original_labels[start:end]) >= 0.5
        )

    return aligned


# ==================================================
# MODEL LOADING
# ==================================================

def load_vad_model(checkpoint_path):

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


# ==================================================
# METRICS
# ==================================================

def create_counts():

    return {
        "tp": 0,
        "tn": 0,
        "fp": 0,
        "fn": 0,
    }


def update_counts(counts, predictions, labels):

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


def calculate_metrics(counts):

    tp = counts["tp"]
    tn = counts["tn"]
    fp = counts["fp"]
    fn = counts["fn"]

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
        2 * precision * recall /
        (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        **counts,
    }


# ==================================================
# MAIN EVALUATION
# ==================================================

def main():

    print("Device:", DEVICE)

    # ----------------------------------------------
    # Load XLS-R
    # ----------------------------------------------

    print("\nLoading XLS-R...")

    feature_extractor = AutoFeatureExtractor.from_pretrained(
        MODEL_NAME
    )

    encoder = Wav2Vec2Model.from_pretrained(
        MODEL_NAME
    ).to(DEVICE)

    encoder.eval()

    print("XLS-R loaded.")

    # ----------------------------------------------
    # Load both VAD models
    # ----------------------------------------------

    print("\nLoading clean-trained model...")

    clean_model = load_vad_model(
        CLEAN_CHECKPOINT
    )

    print("Clean model loaded.")

    print("\nLoading noise-adapted model...")

    adapted_model = load_vad_model(
        ADAPTED_CHECKPOINT
    )

    print("Noise-adapted model loaded.")

    # ----------------------------------------------
    # Load test recordings
    # ----------------------------------------------

    files_by_language = {}

    for language in LANGUAGES:

        files = sorted(
            (TEST_ROOT / language).glob("*.wav")
        )

        if len(files) != 75:

            raise RuntimeError(
                f"Expected 75 test recordings for {language}, "
                f"found {len(files)}"
            )

        files_by_language[language] = files

        print(
            f"{language.upper()}: "
            f"{len(files)} test recordings"
        )

    # Results indexed by (model, category, SNR).
    condition_results = {}
    language_condition_results = {}
    total_conditions = (
        len(NOISE_CATEGORIES)
        * len(SNR_LEVELS)
    )

    condition_index = 0

    # ----------------------------------------------
    # Evaluate all noise categories and SNR levels
    # ----------------------------------------------

    for category in NOISE_CATEGORIES:

        noise_path = (
            Path(category)
            / f"{category}_test.wav"
        )

        print(
            f"\nLoading noise: {noise_path}"
        )

        noise, noise_sr = sf.read(
            noise_path,
            dtype="float32"
        )

        noise = to_mono(noise)

        if noise_sr != SAMPLE_RATE:

            raise ValueError(
                f"Unexpected sample rate: {noise_path}"
            )

        for snr_db in SNR_LEVELS:

            condition_index += 1

            print(
                f"\n[{condition_index}/{total_conditions}] "
                f"{category} | SNR={snr_db} dB"
            )
            clean_counts = create_counts()
            adapted_counts = create_counts()

            language_clean_counts = {
                language: create_counts()
                for language in LANGUAGES
            }

            language_adapted_counts = {
                language: create_counts()
                for language in LANGUAGES
            }

            language_recordings = {
                language: 0
                for language in LANGUAGES
            }

            recordings = 0

            # Same noise segments at every SNR.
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

                    labels_10ms = np.load(
                        label_path
                    )

                    # --------------------------------
                    # Generate ONE common noisy input
                    # --------------------------------

                    noise_segment, noise_index = (
                        get_noise_segment(
                            noise,
                            noise_index,
                            len(speech)
                        )
                    )

                    mixed = mix_speech_noise(
                        speech,
                        labels_10ms,
                        noise_segment,
                        snr_db
                    )

                    # --------------------------------
                    # Extract XLS-R features ONCE
                    # --------------------------------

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

                        lengths = torch.tensor(
                            [features.shape[1]],
                            dtype=torch.long
                        )

                        # Both models receive identical features.
                        clean_logits = clean_model(
                            features,
                            lengths
                        )

                        adapted_logits = adapted_model(
                            features,
                            lengths
                        )

                        clean_predictions = (
                            clean_logits.argmax(dim=-1)
                            .squeeze(0)
                            .cpu()
                            .numpy()
                        )

                        adapted_predictions = (
                            adapted_logits.argmax(dim=-1)
                            .squeeze(0)
                            .cpu()
                            .numpy()
                        )

                    # --------------------------------
                    # Accumulate both model results
                    # --------------------------------

                    if (
                        len(clean_predictions)
                        != len(aligned_labels)
                        or
                        len(adapted_predictions)
                        != len(aligned_labels)
                    ):

                        raise RuntimeError(
                            f"Prediction/label mismatch: {audio_path}"
                        )

                    update_counts(
                        clean_counts,
                        clean_predictions,
                        aligned_labels
                    )

                    update_counts(
                        adapted_counts,
                        adapted_predictions,
                        aligned_labels
                    )
                    # Update overall counters
                    update_counts(
                        clean_counts,
                        clean_predictions,
                        aligned_labels
                    )

                    update_counts(
                        adapted_counts,
                        adapted_predictions,
                        aligned_labels
                    )

                    # Update language-wise counters
                    update_counts(
                        language_clean_counts[language],
                        clean_predictions,
                        aligned_labels
                    )

                    update_counts(
                        language_adapted_counts[language],
                        adapted_predictions,
                        aligned_labels
                    )

                    language_recordings[language] += 1
                    recordings += 1

            # Now outside both recording loops
            clean_metrics = calculate_metrics(
                clean_counts
            )

            adapted_metrics = calculate_metrics(
                adapted_counts
            )

            # Calculate language-wise metrics
            for language in LANGUAGES:

                clean_lang_metrics = calculate_metrics(
                    language_clean_counts[language]
                )

                adapted_lang_metrics = calculate_metrics(
                    language_adapted_counts[language]
                )

                language_condition_results[
                    ("clean_trained", category, snr_db, language)
                ] = clean_lang_metrics

                language_condition_results[
                    ("noise_adapted", category, snr_db, language)
                ] = adapted_lang_metrics

                improvement = (
                    adapted_lang_metrics["f1"]
                    - clean_lang_metrics["f1"]
                ) * 100

                print(
                    f"{language.upper():8} | "
                    f"Clean F1: {clean_lang_metrics['f1']:.4f} | "
                    f"Adapted F1: {adapted_lang_metrics['f1']:.4f} | "
                    f"Change: {improvement:+.2f} pp"
                )
            group = (
                "Seen"
                if category in SEEN_NOISES
                else "Unseen"
            )

            condition_results[
                ("clean_trained", category, snr_db)
            ] = clean_metrics

            condition_results[
                ("noise_adapted", category, snr_db)
            ] = adapted_metrics

            difference = (
                adapted_metrics["f1"]
                - clean_metrics["f1"]
            ) * 100

            print(
                f"Recordings: {recordings} | "
                f"Clean F1: {clean_metrics['f1']:.4f} | "
                f"Adapted F1: {adapted_metrics['f1']:.4f} | "
                f"Change: {difference:+.2f} pp"
            )

    # ==================================================
    # SAVE DETAILED RESULTS
    # ==================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    detailed_rows = []

    for (model_name, category, snr_db), metrics in (
        condition_results.items()
    ):

        detailed_rows.append({
            "model": model_name,
            "noise_category": category,
            "group": (
                "Seen"
                if category in SEEN_NOISES
                else "Unseen"
            ),
            "snr_db": snr_db,
            **metrics,
        })

    detailed_path = (
        OUTPUT_DIR
        / "librivad_comparison_full_by_condition.csv"
    )

    detailed_fields = [
        "model",
        "noise_category",
        "group",
        "snr_db",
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

        writer = csv.DictWriter(
            f,
            fieldnames=detailed_fields
        )

        writer.writeheader()
        writer.writerows(detailed_rows)

    # ==================================================
    # PAPER-STYLE COMPARISON MATRIX
    # ==================================================

    matrix_rows = []

    for snr_db in SNR_LEVELS:

        row = {
            "snr_db": snr_db
        }

        for model_name in (
            "clean_trained",
            "noise_adapted"
        ):

            values = {
                category: condition_results[
                    (model_name, category, snr_db)
                ]["f1"]
                for category in NOISE_CATEGORIES
            }

            for category, value in values.items():
                row[
                    f"{model_name}_{category}"
                ] = value

            seen_values = [
                values[name]
                for name in SEEN_NOISES
            ]

            unseen_values = [
    values[name]
    for name in NOISE_CATEGORIES
    if name not in SEEN_NOISES
]

            row[
                f"{model_name}_seen_macro_f1"
            ] = float(np.mean(seen_values))

            row[
                f"{model_name}_unseen_macro_f1"
            ] = float(np.mean(unseen_values))

            row[
                f"{model_name}_all_noise_macro_f1"
            ] = float(np.mean(list(values.values())))

        row["seen_improvement_pp"] = (
            row["noise_adapted_seen_macro_f1"]
            - row["clean_trained_seen_macro_f1"]
        ) * 100

        row["unseen_improvement_pp"] = (
            row["noise_adapted_unseen_macro_f1"]
            - row["clean_trained_unseen_macro_f1"]
        ) * 100

        row["overall_improvement_pp"] = (
            row["noise_adapted_all_noise_macro_f1"]
            - row["clean_trained_all_noise_macro_f1"]
        ) * 100

        matrix_rows.append(row)

    matrix_fields = [
        "snr_db"
    ]

    for model_name in (
        "clean_trained",
        "noise_adapted"
    ):

        matrix_fields.extend(
            [
                f"{model_name}_{category}"
                for category in NOISE_CATEGORIES
            ]
        )

        matrix_fields.extend([
            f"{model_name}_seen_macro_f1",
            f"{model_name}_unseen_macro_f1",
            f"{model_name}_all_noise_macro_f1",
        ])

    matrix_fields.extend([
        "seen_improvement_pp",
        "unseen_improvement_pp",
        "overall_improvement_pp",
    ])

    matrix_path = (
        OUTPUT_DIR
        / "librivad_comparison_full_matrix.csv"
    )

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

    # ==================================================
    # FINAL SUMMARY
    # ==================================================

    print("\n" + "=" * 70)
    print("LIBRIVAD MODEL COMPARISON COMPLETED")
    print("=" * 70)

    print(
        f"{'SNR':>7} | "
        f"{'Clean Seen':>11} | "
        f"{'Adapted Seen':>12} | "
        f"{'Clean Unseen':>12} | "
        f"{'Adapted Unseen':>14} | "
        f"{'Overall Δ':>10}"
    )

    for row in matrix_rows:

        print(
            f"{row['snr_db']:>7} | "
            f"{row['clean_trained_seen_macro_f1']:.4f}      | "
            f"{row['noise_adapted_seen_macro_f1']:.4f}       | "
            f"{row['clean_trained_unseen_macro_f1']:.4f}       | "
            f"{row['noise_adapted_unseen_macro_f1']:.4f}         | "
            f"{row['overall_improvement_pp']:+.2f} pp"
        )

    print("\nDetailed results:", detailed_path)
    print("Comparison matrix:", matrix_path)

    print("\nTotal conditions:", total_conditions)
    print("Recordings per condition: 300")
    print("Models compared: 2")


    # ==========================================
    # LANGUAGE-WISE RESULTS
    # ==========================================

    language_rows = []

    for (model_name, category, snr_db, language), metrics in (
        language_condition_results.items()
    ):

        language_rows.append({
            "model": model_name,
            "language": language,
            "noise_category": category,
            "group": (
                "Seen"
                if category in SEEN_NOISES
                else "Unseen"
            ),
            "snr_db": snr_db,
            **metrics
        })

    language_detailed_path = (
        OUTPUT_DIR
        / "librivad_language_comparison_by_condition.csv"
    )

    language_fields = [
        "model",
        "language",
        "noise_category",
        "group",
        "snr_db",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "tp",
        "tn",
        "fp",
        "fn"
    ]

    with language_detailed_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=language_fields
        )

        writer.writeheader()
        writer.writerows(language_rows)

    # ==========================================
    # LANGUAGE-WISE SUMMARY MATRIX
    # ==========================================

    language_matrix = []

    for language in LANGUAGES:

        for snr_db in SNR_LEVELS:

            row = {
                "language": language,
                "snr_db": snr_db
            }

            for model_name in (
                "clean_trained",
                "noise_adapted"
            ):

                values = {
                    category: language_condition_results[
                        (model_name, category, snr_db, language)
                    ]["f1"]
                    for category in NOISE_CATEGORIES
                }

                seen_values = [
                    values[name]
                    for name in SEEN_NOISES
                ]

                unseen_values = [
                    values[name]
                    for name in NOISE_CATEGORIES
                    if name not in SEEN_NOISES
                ]

                row[f"{model_name}_seen_f1"] = float(
                    np.mean(seen_values)
                )

                row[f"{model_name}_unseen_f1"] = float(
                    np.mean(unseen_values)
                )

                row[f"{model_name}_overall_f1"] = float(
                    np.mean(list(values.values()))
                )

            row["seen_improvement_pp"] = (
                row["noise_adapted_seen_f1"]
                - row["clean_trained_seen_f1"]
            ) * 100

            row["unseen_improvement_pp"] = (
                row["noise_adapted_unseen_f1"]
                - row["clean_trained_unseen_f1"]
            ) * 100

            row["overall_improvement_pp"] = (
                row["noise_adapted_overall_f1"]
                - row["clean_trained_overall_f1"]
            ) * 100

            language_matrix.append(row)

    language_matrix_path = (
        OUTPUT_DIR
        / "librivad_language_comparison_matrix.csv"
    )

    with language_matrix_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        fields = list(language_matrix[0].keys())

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(language_matrix)

    print("\nLANGUAGE-WISE RESULTS SAVED")
    print("Detailed:", language_detailed_path)
    print("Summary:", language_matrix_path)

if __name__ == "__main__":
    main()

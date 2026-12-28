
from pathlib import Path
import random

import numpy as np
import soundfile as sf
import torch

from transformers import AutoFeatureExtractor, Wav2Vec2Model


# ------------------------------------------------
# Configuration
# ------------------------------------------------

MODEL_NAME = "facebook/wav2vec2-xls-r-300m"

INPUT_ROOT = Path("data_full_split")

OUTPUT_ROOT = Path("features_librivad")
SAMPLE_RATE = 16000

LANGUAGES = [
    "english",
    "french",
    "german",
    "spanish",
]

SEEN_CATEGORIES = [
    "Nature_noise",
    "Office_noise",
    "Public_noise",
    "Street_noise",
    "Transport_noise",
    "City_noise",
]

SNR_LEVELS = [-5, 0, 5, 10, 15, 20]

TRAIN_VARIANTS = 3

# Pilot: use only 2 recordings per language.
# Change to None for the full dataset later.
LIMIT_PER_LANGUAGE = None

SEED = 42

DEVICE = torch.device("cpu")


# ------------------------------------------------
# Signal processing
# ------------------------------------------------

def rms(signal):
    signal = np.asarray(signal, dtype=np.float64)
    return np.sqrt(np.mean(signal ** 2) + 1e-12)


def to_mono(audio):
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    return audio.astype(np.float32)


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


def mix_speech_noise(
    speech,
    labels,
    noise,
    snr_db,
    rng
):
    # Expand the original 10 ms labels to samples.
    active_mask = np.repeat(
        labels == 1,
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

    # Select a random continuous noise segment.
    if len(noise) >= len(speech):

        start = rng.randrange(
            len(noise) - len(speech) + 1
        )

        noise_segment = noise[
            start:start + len(speech)
        ]

    else:

        repeats = int(
            np.ceil(
                (len(speech) + len(noise))
                / len(noise)
            )
        )

        extended = np.tile(noise, repeats)

        start = rng.randrange(len(noise))

        noise_segment = extended[
            start:start + len(speech)
        ]

    noise_rms = rms(noise_segment)

    if speech_rms < 1e-8 or noise_rms < 1e-8:
        raise ValueError("Nearly silent speech or noise.")

    noise_scale = (
        speech_rms /
        (noise_rms * (10 ** (snr_db / 20.0)))
    )

    mixed = (
        speech +
        noise_segment * noise_scale
    )

    # Apply one common scaling factor if necessary.
    peak = np.max(np.abs(mixed))

    if peak > 0.99:
        mixed = mixed * (0.99 / peak)

    return mixed.astype(np.float32)


# ------------------------------------------------
# Dataset helpers
# ------------------------------------------------

def load_noise(category, split, cache):

    key = (category, split)

    if key not in cache:

        noise_path = (
            Path(category) /
            f"{category}_{split}.wav"
        )

        if not noise_path.exists():
            raise FileNotFoundError(noise_path)

        noise, sr = sf.read(
            noise_path,
            dtype="float32"
        )

        noise = to_mono(noise)

        if sr != SAMPLE_RATE:
            raise ValueError(
                f"Unexpected sample rate: {noise_path}"
            )

        if len(noise) == 0:
            raise ValueError(
                f"Empty noise file: {noise_path}"
            )

        cache[key] = noise

    return cache[key]


def get_conditions():

    return [
        (category, snr)
        for category in SEEN_CATEGORIES
        for snr in SNR_LEVELS
    ]


def assign_train_conditions(count, rng):

    all_conditions = get_conditions()
    pool = []

    while len(pool) < count * TRAIN_VARIANTS:

        cycle = all_conditions.copy()
        rng.shuffle(cycle)

        pool.extend(cycle)

    assignments = []

    for i in range(count):

        start = i * TRAIN_VARIANTS

        assignments.append(
            pool[start:start + TRAIN_VARIANTS]
        )

    return assignments


# ------------------------------------------------
# XLS-R extraction
# ------------------------------------------------

def extract_features(
    audio,
    labels,
    feature_extractor,
    encoder
):

    inputs = feature_extractor(
        audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt"
    )

    with torch.inference_mode():

        outputs = encoder(
            input_values=inputs.input_values.to(DEVICE)
        )

    features = (
        outputs.last_hidden_state
        .squeeze(0)
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    aligned_labels = align_labels(
        labels,
        features.shape[0]
    )

    return features, aligned_labels


def save_feature_file(
    output_path,
    audio,
    labels,
    feature_extractor,
    encoder
):

    if output_path.exists():
        return False

    features, aligned_labels = extract_features(
        audio,
        labels,
        feature_extractor,
        encoder
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez(
        output_path,
        features=features,
        labels=aligned_labels
    )

    return True


# ------------------------------------------------
# Main
# ------------------------------------------------

def main():

    rng = random.Random(SEED)

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    print("Device:", DEVICE)
    print("Output:", OUTPUT_ROOT)

    print("\nLoading XLS-R...")

    feature_extractor = (
        AutoFeatureExtractor.from_pretrained(
            MODEL_NAME
        )
    )

    encoder = Wav2Vec2Model.from_pretrained(
        MODEL_NAME
    ).to(DEVICE)

    encoder.eval()

    print("XLS-R loaded.")

    noise_cache = {}

    train_processed = 0
    val_processed = 0

    # ============================================
    # TRAINING DATA
    # ============================================

    print("\nPreparing training features...")
    print("=" * 60)

    for language in LANGUAGES:

        input_dir = (
            INPUT_ROOT / "train" / language
        )

        audio_files = sorted(
            input_dir.glob("*.wav")
        )

        if LIMIT_PER_LANGUAGE is not None:
            audio_files = audio_files[
                :LIMIT_PER_LANGUAGE
            ]

        assignments = assign_train_conditions(
            len(audio_files),
            rng
        )

        print(
            f"\nTRAIN | {language.upper()} | "
            f"{len(audio_files)} recordings"
        )

        for index, audio_path in enumerate(audio_files):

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

            labels = np.load(label_path)

            for variant, (category, snr) in enumerate(
                assignments[index]
            ):

                noise = load_noise(
                    category,
                    "train",
                    noise_cache
                )

                mixed = mix_speech_noise(
                    speech,
                    labels,
                    noise,
                    snr,
                    rng
                )

                output_path = (
                    OUTPUT_ROOT
                    / "train"
                    / language
                    / category
                    / f"{snr}dB"
                    / f"{audio_path.stem}_aug{variant}.npz"
                )

                created = save_feature_file(
                    output_path,
                    mixed,
                    labels,
                    feature_extractor,
                    encoder
                )

                if created:
                    train_processed += 1

            print(
                f"[{index + 1}/{len(audio_files)}] "
                f"{audio_path.name} | "
                f"{TRAIN_VARIANTS} variants"
            )

    # ============================================
    # VALIDATION DATA
    # ============================================

    print("\nPreparing validation features...")
    print("=" * 60)

    conditions = get_conditions()

    for language in LANGUAGES:

        input_dir = (
            INPUT_ROOT / "validation" / language
        )

        audio_files = sorted(
            input_dir.glob("*.wav")
        )

        if LIMIT_PER_LANGUAGE is not None:
            audio_files = audio_files[
                :LIMIT_PER_LANGUAGE
            ]

        print(
            f"\nVALIDATION | {language.upper()} | "
            f"{len(audio_files)} recordings"
        )

        for index, audio_path in enumerate(audio_files):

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

            labels = np.load(label_path)

            for category, snr in conditions:

                noise = load_noise(
                    category,
                    "val",
                    noise_cache
                )

                mixed = mix_speech_noise(
                    speech,
                    labels,
                    noise,
                    snr,
                    rng
                )

                output_path = (
                    OUTPUT_ROOT
                    / "validation"
                    / language
                    / category
                    / f"{snr}dB"
                    / f"{audio_path.stem}.npz"
                )

                created = save_feature_file(
                    output_path,
                    mixed,
                    labels,
                    feature_extractor,
                    encoder
                )

                if created:
                    val_processed += 1

            print(
                f"[{index + 1}/{len(audio_files)}] "
                f"{audio_path.name} | "
                f"{len(conditions)} conditions"
            )

    print("\n" + "=" * 60)
    print("LIBRIVAD FEATURE GENERATION COMPLETED")
    print("=" * 60)

    print("New training features:", train_processed)
    print("New validation features:", val_processed)

    print("Output:", OUTPUT_ROOT)


if __name__ == "__main__":
    main()

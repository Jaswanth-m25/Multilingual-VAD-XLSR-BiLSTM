from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from transformers import AutoFeatureExtractor, Wav2Vec2Model


MODEL_NAME = "facebook/wav2vec2-xls-r-300m"

INPUT_ROOT = Path("data_noisy_5db")
OUTPUT_ROOT = Path("features_noisy_5db")
SPLITS = [
    "train",
    "validation",
    "test",
]

LANGUAGES = [
    "english",
    "french",
    "german",
    "spanish",
]


def align_labels(original_labels, target_steps):
    """
    Convert 10-ms VAD labels to the temporal
    resolution produced by XLS-R using majority voting.
    """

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

        segment = original_labels[start:end]

        aligned[i] = int(
            np.mean(segment) >= 0.5
        )

    return aligned


def main():

    device = torch.device("cpu")

    print("Loading XLS-R...")

    feature_extractor = (
        AutoFeatureExtractor.from_pretrained(
            MODEL_NAME
        )
    )

    model = Wav2Vec2Model.from_pretrained(
        MODEL_NAME
    )

    model.to(device)
    model.eval()

    print("XLS-R loaded.\n")

    total_processed = 0

    for split in SPLITS:

        for language in LANGUAGES:

            input_dir = (
                INPUT_ROOT
                / split
                / language
            )

            output_dir = (
                OUTPUT_ROOT
                / split
                / language
            )

            output_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            audio_files = sorted(
                input_dir.glob("*.wav")
            )

            print(
                f"\n{split.upper()} | "
                f"{language.upper()} | "
                f"{len(audio_files)} files"
            )

            for index, audio_path in enumerate(
                audio_files
            ):

                output_path = (
                    output_dir
                    / f"{audio_path.stem}.npz"
                )

                label_path = (
                    audio_path.with_suffix(".npy")
                )

                if output_path.exists():

                    print(
                        f"[{index + 1}/{len(audio_files)}] "
                        f"Already exists: "
                        f"{audio_path.name}"
                    )

                    continue

                audio, sample_rate = sf.read(
                    audio_path,
                    dtype="float32"
                )

                if audio.ndim > 1:

                    audio = np.mean(
                        audio,
                        axis=1
                    ).astype(np.float32)

                if sample_rate != 16000:
                    raise RuntimeError(
                        f"Unexpected sample rate "
                        f"{sample_rate}: "
                        f"{audio_path}"
                    )

                labels_10ms = np.load(
                    label_path
                )

                inputs = feature_extractor(
                    audio,
                    sampling_rate=sample_rate,
                    return_tensors="pt"
                )

                input_values = (
                    inputs.input_values.to(device)
                )

                with torch.no_grad():

                    outputs = model(
                        input_values=input_values
                    )

                features = (
                    outputs.last_hidden_state
                    .squeeze(0)
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )

                aligned_labels = align_labels(
                    labels_10ms,
                    features.shape[0]
                )

                if (
                    features.shape[0]
                    != len(aligned_labels)
                ):
                    raise RuntimeError(
                        f"Alignment mismatch: "
                        f"{audio_path}"
                    )

                np.savez(
                    output_path,
                    features=features,
                    labels=aligned_labels
                )

                print(
                    f"[{index + 1}/{len(audio_files)}] "
                    f"{audio_path.name} "
                    f"→ {features.shape}"
                )

                total_processed += 1

    print(
        f"\nFinished. "
        f"Processed: {total_processed} files"
    )


if __name__ == "__main__":
    main()
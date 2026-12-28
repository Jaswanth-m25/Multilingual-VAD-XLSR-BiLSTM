from pathlib import Path
import numpy as np
import soundfile as sf

ROOT = Path("data_split")

SPLITS = ["train", "validation", "test"]
LANGUAGES = ["english", "french", "german", "spanish"]

FRAME_DURATION = 0.010  # 10 ms


def verify_language(split, language):
    folder = ROOT / split / language

    audio_files = sorted(folder.glob("*.wav"))

    total_audio = 0
    total_speech_frames = 0
    total_non_speech_frames = 0
    problems = 0

    for audio_file in audio_files:

        label_file = audio_file.with_suffix(".npy")

        if not label_file.exists():
            print(
                f"Missing label: {split}/{language}/{audio_file.name}"
            )
            problems += 1
            continue

        try:
            audio, sample_rate = sf.read(
                audio_file,
                dtype="float32"
            )

            labels = np.load(label_file)

            expected_frames = int(
                np.ceil(len(audio) / sample_rate / FRAME_DURATION)
            )

            if len(labels) != expected_frames:
                print(
                    f"Frame mismatch: {audio_file.name} "
                    f"audio_frames={expected_frames}, "
                    f"labels={len(labels)}"
                )
                problems += 1
                continue

            if not np.all(np.isin(labels, [0, 1])):
                print(
                    f"Invalid labels: {audio_file.name}"
                )
                problems += 1
                continue

            total_audio += 1
            total_speech_frames += np.sum(labels == 1)
            total_non_speech_frames += np.sum(labels == 0)

        except Exception as e:
            print(
                f"Error reading {audio_file.name}: {e}"
            )
            problems += 1

    total_frames = (
        total_speech_frames +
        total_non_speech_frames
    )

    speech_percent = (
        100 * total_speech_frames / total_frames
        if total_frames > 0 else 0
    )

    print(
        f"{split:10s} | "
        f"{language:8s} | "
        f"audio={total_audio:3d} | "
        f"speech={total_speech_frames:7d} | "
        f"non-speech={total_non_speech_frames:7d} | "
        f"speech%={speech_percent:6.2f} | "
        f"problems={problems}"
    )


def main():
    print("\nDataset verification")
    print("-" * 95)

    print(
        f"{'Split':10s} | "
        f"{'Language':8s} | "
        f"{'Audio':5s} | "
        f"{'Speech':7s} | "
        f"{'NonSpeech':9s} | "
        f"{'Speech%':7s} | "
        f"{'Problems'}"
    )

    print("-" * 95)

    for split in SPLITS:
        for language in LANGUAGES:
            verify_language(split, language)

    print("-" * 95)
    print("Verification completed.")


if __name__ == "__main__":
    main()
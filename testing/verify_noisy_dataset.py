from pathlib import Path
import numpy as np
import soundfile as sf


ROOT = Path("data_noisy")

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


def main():

    total = 0
    problems = 0

    print("\nNoisy dataset verification")
    print("-" * 80)

    for split in SPLITS:

        for language in LANGUAGES:

            folder = ROOT / split / language

            audio_files = sorted(
                folder.glob("*.wav")
            )

            matched = 0

            for audio_file in audio_files:

                label_file = audio_file.with_suffix(".npy")

                if not label_file.exists():
                    print(
                        "Missing label:",
                        audio_file
                    )
                    problems += 1
                    continue

                try:
                    audio, sample_rate = sf.read(
                        audio_file,
                        dtype="float32"
                    )

                    labels = np.load(
                        label_file
                    )

                    expected_frames = int(
                        np.ceil(
                            len(audio)
                            / sample_rate
                            / 0.010
                        )
                    )

                    if len(labels) != expected_frames:
                        print(
                            "Frame mismatch:",
                            audio_file
                        )
                        problems += 1
                        continue

                    if not np.all(
                        np.isin(labels, [0, 1])
                    ):
                        print(
                            "Invalid labels:",
                            audio_file
                        )
                        problems += 1
                        continue

                    matched += 1
                    total += 1

                except Exception as e:

                    print(
                        "Error:",
                        audio_file,
                        e
                    )
                    problems += 1

            print(
                f"{split:10s} | "
                f"{language:8s} | "
                f"audio={len(audio_files):3d} | "
                f"matched={matched:3d}"
            )

    print("-" * 80)
    print("Total valid recordings:", total)
    print("Problems:", problems)


if __name__ == "__main__":
    main()
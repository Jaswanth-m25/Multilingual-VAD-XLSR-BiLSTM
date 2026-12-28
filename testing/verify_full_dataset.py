from pathlib import Path

LANGUAGES = [
    "english",
    "french",
    "german",
    "spanish",
]

ROOT = Path("data")


def main():

    total = 0

    print("\nFull dataset verification")
    print("-" * 50)

    for language in LANGUAGES:

        folder = ROOT / language

        audio_files = sorted(
            folder.glob("*.wav")
        )

        label_files = sorted(
            folder.glob("*.npy")
        )

        matching = 0

        for audio in audio_files:

            label = audio.with_suffix(".npy")

            if label.exists():
                matching += 1

        print(
            f"{language:8s} | "
            f"audio={len(audio_files):3d} | "
            f"labels={len(label_files):3d} | "
            f"matched={matching:3d}"
        )

        total += matching

    print("-" * 50)
    print(f"Total matched recordings: {total}")

    if total == 2000:
        print("Dataset is ready for the new split.")
    else:
        print("WARNING: Expected 2000 matched recordings.")


if __name__ == "__main__":
    main()
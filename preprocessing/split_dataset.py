from pathlib import Path
import random
import shutil


INPUT_ROOT = Path("data")
OUTPUT_ROOT = Path("data_split")

LANGUAGES = [
    "english",
    "french",
    "german",
    "spanish",
]

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SEED = 42


def split_language(language):
    source_dir = INPUT_ROOT / language

    audio_files = sorted(
        source_dir.glob("*.wav")
    )

    if not audio_files:
        print(f"No audio files found for {language}")
        return

    random.Random(SEED).shuffle(audio_files)

    total = len(audio_files)

    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    train_files = audio_files[:train_end]
    val_files = audio_files[train_end:val_end]
    test_files = audio_files[val_end:]

    splits = {
        "train": train_files,
        "validation": val_files,
        "test": test_files,
    }

    for split_name, files in splits.items():

        output_dir = (
            OUTPUT_ROOT
            / split_name
            / language
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        for audio_file in files:

            label_file = audio_file.with_suffix(".npy")

            if not label_file.exists():
                print(
                    f"WARNING: Missing label for "
                    f"{audio_file.name}"
                )
                continue

            shutil.copy2(
                audio_file,
                output_dir / audio_file.name
            )

            shutil.copy2(
                label_file,
                output_dir / label_file.name
            )

    print(
        f"{language}: "
        f"train={len(train_files)}, "
        f"val={len(val_files)}, "
        f"test={len(test_files)}"
    )


def main():

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Creating train/validation/test split...\n")

    for language in LANGUAGES:
        split_language(language)

    print("\nSplit completed.")


if __name__ == "__main__":
    main()
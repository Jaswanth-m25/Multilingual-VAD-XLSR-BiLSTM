from pathlib import Path
import random
import shutil


INPUT_ROOT = Path("data")
OUTPUT_ROOT = Path("data_full_split")

LANGUAGES = [
    "english",
    "french",
    "german",
    "spanish",
]

TRAIN_COUNT = 350
VAL_COUNT = 75
TEST_COUNT = 75

SEED = 42


def split_language(language):
    source_dir = INPUT_ROOT / language

    audio_files = sorted(
        source_dir.glob("*.wav")
    )

    if len(audio_files) != 500:
        raise RuntimeError(
            f"{language}: expected 500 audio files, "
            f"found {len(audio_files)}"
        )

    rng = random.Random(SEED)
    rng.shuffle(audio_files)

    train_files = audio_files[:TRAIN_COUNT]

    val_files = audio_files[
        TRAIN_COUNT:
        TRAIN_COUNT + VAL_COUNT
    ]

    test_files = audio_files[
        TRAIN_COUNT + VAL_COUNT:
    ]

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
            exist_ok=True
        )

        for audio_file in files:

            label_file = audio_file.with_suffix(".npy")

            if not label_file.exists():
                raise RuntimeError(
                    f"Missing label: {label_file}"
                )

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
        f"validation={len(val_files)}, "
        f"test={len(test_files)}"
    )


def main():

    print("Creating full dataset split...\n")

    for language in LANGUAGES:
        split_language(language)

    print("\nSplit completed.")

    print("\nExpected totals:")
    print("Train       = 1400")
    print("Validation  = 300")
    print("Test        = 300")
    print("Total       = 2000")


if __name__ == "__main__":
    main()
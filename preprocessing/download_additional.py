import io
import time
from pathlib import Path

import numpy as np
import requests
import soundfile as sf


DATASET = "AAdonis/multilingual_audio_alignments"

LANGUAGES = [
    "english",
    "french",
    "german",
    "spanish",
]

START_OFFSET = 100
END_OFFSET = 500

BATCH_SIZE = 100

FRAME_DURATION = 0.010

OUTPUT_ROOT = Path("data")

ROWS_URL = "https://datasets-server.huggingface.co/rows"


def get_rows(language, offset, length):
    params = {
        "dataset": DATASET,
        "config": language,
        "split": "train",
        "offset": offset,
        "length": length,
    }

    response = requests.get(
        ROWS_URL,
        params=params,
        timeout=60,
    )

    response.raise_for_status()

    return response.json()["rows"]


def download_audio(url, retries=3):

    for attempt in range(retries):

        try:
            response = requests.get(
                url,
                timeout=120,
            )

            response.raise_for_status()

            return response.content

        except Exception as e:

            print(
                f"    Download failed "
                f"(attempt {attempt + 1}/{retries}): {e}"
            )

            if attempt < retries - 1:
                time.sleep(2)

    return None


def create_vad_labels(words, duration):

    num_frames = int(
        np.ceil(duration / FRAME_DURATION)
    )

    labels = np.zeros(
        num_frames,
        dtype=np.int8
    )

    for word in words:

        start = float(word["start"])
        end = float(word["end"])

        start_frame = int(
            np.floor(start / FRAME_DURATION)
        )

        end_frame = int(
            np.ceil(end / FRAME_DURATION)
        )

        start_frame = max(0, start_frame)
        end_frame = min(num_frames, end_frame)

        labels[start_frame:end_frame] = 1

    return labels


def process_language(language):

    language_dir = OUTPUT_ROOT / language

    language_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 60)
    print(f"Downloading additional data: {language.upper()}")
    print("=" * 60)

    successful = 0

    for batch_start in range(
        START_OFFSET,
        END_OFFSET,
        BATCH_SIZE
    ):

        batch_end = min(
            batch_start + BATCH_SIZE,
            END_OFFSET
        )

        batch_length = batch_end - batch_start

        print(
            f"\nRequesting dataset rows "
            f"{batch_start} to {batch_end - 1}"
        )

        rows = get_rows(
            language,
            batch_start,
            batch_length
        )

        print(
            f"Retrieved {len(rows)} samples."
        )

        for position, row_item in enumerate(rows):

            dataset_index = batch_start + position

            row = row_item["row"]

            audio_path = (
                language_dir
                / f"audio_{dataset_index:04d}.wav"
            )

            label_path = (
                language_dir
                / f"audio_{dataset_index:04d}.npy"
            )

            if (
                audio_path.exists()
                and label_path.exists()
            ):
                print(
                    f"[{dataset_index:04d}] Already exists"
                )
                successful += 1
                continue

            audio_url = row["audio"][0]["src"]

            print(
                f"[{dataset_index:04d}] "
                f"Downloading..."
            )

            audio_bytes = download_audio(
                audio_url
            )

            if audio_bytes is None:
                print(
                    "    Skipping sample."
                )
                continue

            try:

                audio, sample_rate = sf.read(
                    io.BytesIO(audio_bytes),
                    dtype="float32"
                )

                if sample_rate != 16000:
                    print(
                        f"    Unexpected sample rate: "
                        f"{sample_rate}"
                    )
                    continue

                if audio.ndim > 1:
                    audio = np.mean(
                        audio,
                        axis=1
                    ).astype(np.float32)

                duration = len(audio) / sample_rate

                labels = create_vad_labels(
                    row["words"],
                    duration
                )

                sf.write(
                    audio_path,
                    audio,
                    sample_rate
                )

                np.save(
                    label_path,
                    labels
                )

                print(
                    f"    Duration: {duration:.2f}s | "
                    f"Frames: {len(labels)}"
                )

                successful += 1

            except Exception as e:

                print(
                    f"    Processing error: {e}"
                )

    print(
        f"\n{language}: "
        f"{successful}/{END_OFFSET - START_OFFSET} "
        f"additional samples successful"
    )


def main():

    for language in LANGUAGES:
        process_language(language)

    print(
        "\nAdditional dataset creation completed."
    )


if __name__ == "__main__":
    main()
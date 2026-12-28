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

SAMPLES_PER_LANGUAGE = 100

FRAME_DURATION = 0.010  # 10 ms

OUTPUT_ROOT = Path("data")

ROWS_URL = "https://datasets-server.huggingface.co/rows"


def get_rows(language: str, offset: int, length: int = 100):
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


def download_audio(url: str, retries: int = 3):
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


def create_vad_labels(
    words,
    duration,
    frame_duration=FRAME_DURATION,
):
    num_frames = int(np.ceil(duration / frame_duration))

    labels = np.zeros(
        num_frames,
        dtype=np.int8,
    )

    for word in words:

        start = float(word["start"])
        end = float(word["end"])

        start_frame = int(
            np.floor(start / frame_duration)
        )

        end_frame = int(
            np.ceil(end / frame_duration)
        )

        start_frame = max(
            0,
            start_frame,
        )

        end_frame = min(
            num_frames,
            end_frame,
        )

        labels[start_frame:end_frame] = 1

    return labels


def process_language(language):

    language_dir = OUTPUT_ROOT / language
    language_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"\n{'=' * 60}"
    )

    print(
        f"Downloading language: {language}"
    )

    print(
        f"{'=' * 60}"
    )

    rows = get_rows(
        language,
        offset=0,
        length=SAMPLES_PER_LANGUAGE,
    )

    print(
        f"Retrieved {len(rows)} samples."
    )

    successful = 0

    for index, row_item in enumerate(rows):

        row = row_item["row"]

        audio_url = row["audio"][0]["src"]

        print(
            f"\n[{index + 1}/{len(rows)}] "
            f"{language}"
        )

        audio_bytes = download_audio(
            audio_url
        )

        if audio_bytes is None:
            print("    Skipping sample.")
            continue

        try:
            audio, sample_rate = sf.read(
                io.BytesIO(audio_bytes),
                dtype="float32",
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
                    axis=1,
                ).astype(np.float32)

            duration = (
                len(audio) / sample_rate
            )

            labels = create_vad_labels(
                row["words"],
                duration,
            )

            audio_path = (
                language_dir
                / f"audio_{index:04d}.wav"
            )

            label_path = (
                language_dir
                / f"audio_{index:04d}.npy"
            )

            sf.write(
                audio_path,
                audio,
                sample_rate,
            )

            np.save(
                label_path,
                labels,
            )

            print(
                f"    Saved audio: "
                f"{audio_path}"
            )

            print(
                f"    Saved labels: "
                f"{label_path}"
            )

            print(
                f"    Duration: "
                f"{duration:.2f}s"
            )

            print(
                f"    Frames: "
                f"{len(labels)}"
            )

            print(
                f"    Speech frames: "
                f"{np.sum(labels == 1)}"
            )

            successful += 1

        except Exception as e:

            print(
                f"    Processing error: {e}"
            )

    print(
        f"\n{language}: "
        f"{successful}/{len(rows)} successful"
    )


def main():

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Starting multilingual dataset creation")

    for language in LANGUAGES:

        process_language(language)

    print(
        "\nDataset creation completed."
    )


if __name__ == "__main__":
    main()
import io
from pathlib import Path

import requests
import soundfile as sf


DATASET = "corypaik/musan"

ROWS_URL = "https://datasets-server.huggingface.co/rows"

OUTPUT_DIR = Path("noise_pool")

NUM_NOISE_FILES = 30


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    params = {
        "dataset": DATASET,
        "config": "noise",
        "split": "train",
        "offset": 0,
        "length": NUM_NOISE_FILES
    }

    print("Getting noise samples...")

    response = requests.get(
        ROWS_URL,
        params=params,
        timeout=60
    )

    response.raise_for_status()

    rows = response.json()["rows"]

    print(
        f"Retrieved {len(rows)} noise samples."
    )

    successful = 0

    for i, item in enumerate(rows):

        row = item["row"]

        audio_url = row["audio"][0]["src"]

        print(
            f"[{i + 1}/{len(rows)}] "
            f"Downloading noise..."
        )

        audio_response = requests.get(
            audio_url,
            timeout=120
        )

        audio_response.raise_for_status()

        audio, sample_rate = sf.read(
            io.BytesIO(audio_response.content),
            dtype="float32"
        )

        if audio.ndim > 1:
            audio = audio.mean(
                axis=1
            ).astype("float32")

        if sample_rate != 16000:
            print(
                f"    Skipping: sample rate "
                f"{sample_rate}"
            )
            continue

        output_path = (
            OUTPUT_DIR
            / f"noise_{i:03d}.wav"
        )

        sf.write(
            output_path,
            audio,
            sample_rate
        )

        print(
            f"    Saved: {output_path}"
        )

        successful += 1

    print(
        f"\nNoise pool completed: "
        f"{successful}/{NUM_NOISE_FILES}"
    )


if __name__ == "__main__":
    main()
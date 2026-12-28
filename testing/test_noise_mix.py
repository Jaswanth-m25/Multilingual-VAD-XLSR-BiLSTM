import io
from pathlib import Path

import numpy as np
import requests
import soundfile as sf


DATASET = "corypaik/musan"

NOISE_URL = "https://datasets-server.huggingface.co/rows"

# Use one of our existing clean training files
SPEECH_PATH = Path(
    "data_full_split/train/english/audio_0001.wav"
)

OUTPUT_PATH = Path(
    "testing/english_audio_0001_10db.wav"
)

SNR_DB = 10.0


def rms(signal):
    return np.sqrt(
        np.mean(signal ** 2) + 1e-12
    )


def get_noise_audio():
    params = {
        "dataset": DATASET,
        "config": "noise",
        "split": "train",
        "offset": 0,
        "length": 1,
    }

    response = requests.get(
        NOISE_URL,
        params=params,
        timeout=60,
    )

    response.raise_for_status()

    row = response.json()["rows"][0]["row"]

    audio_url = row["audio"][0]["src"]

    audio_response = requests.get(
        audio_url,
        timeout=60,
    )

    audio_response.raise_for_status()

    noise, sample_rate = sf.read(
        io.BytesIO(audio_response.content),
        dtype="float32",
    )

    if noise.ndim > 1:
        noise = np.mean(
            noise,
            axis=1
        ).astype(np.float32)

    return noise, sample_rate


def match_length(noise, target_length):
    """Repeat/crop noise to match speech length."""

    if len(noise) >= target_length:
        return noise[:target_length]

    repeats = int(
        np.ceil(
            target_length / len(noise)
        )
    )

    noise = np.tile(
        noise,
        repeats
    )

    return noise[:target_length]


def mix_at_snr(speech, noise, snr_db):

    speech_power = np.mean(
        speech ** 2
    )

    noise_power = np.mean(
        noise ** 2
    )

    if noise_power < 1e-12:
        raise ValueError(
            "Noise signal is almost silent."
        )

    desired_noise_power = (
        speech_power /
        (10 ** (snr_db / 10))
    )

    scale = np.sqrt(
        desired_noise_power /
        noise_power
    )

    scaled_noise = noise * scale

    mixed = speech + scaled_noise

    # Prevent clipping
    max_value = np.max(
        np.abs(mixed)
    )

    if max_value > 0.99:
        mixed = (
            mixed / max_value * 0.99
        )

    return mixed.astype(np.float32)


def main():

    print("Loading speech audio...")

    speech, speech_sr = sf.read(
        SPEECH_PATH,
        dtype="float32",
    )

    if speech.ndim > 1:
        speech = np.mean(
            speech,
            axis=1
        ).astype(np.float32)

    print(
        "Speech duration:",
        len(speech) / speech_sr,
        "seconds"
    )

    print("\nDownloading noise...")

    noise, noise_sr = get_noise_audio()

    print(
        "Noise duration:",
        len(noise) / noise_sr,
        "seconds"
    )

    if speech_sr != 16000:
        raise ValueError(
            f"Unexpected speech sample rate: "
            f"{speech_sr}"
        )

    if noise_sr != 16000:
        raise ValueError(
            f"Unexpected noise sample rate: "
            f"{noise_sr}"
        )

    noise = match_length(
        noise,
        len(speech)
    )

    print(
        f"\nMixing at {SNR_DB} dB SNR..."
    )

    mixed = mix_at_snr(
        speech,
        noise,
        SNR_DB
    )

    sf.write(
        OUTPUT_PATH,
        mixed,
        speech_sr
    )

    print(
        "\nNoisy audio created:"
    )

    print(OUTPUT_PATH)

    print(
        "Final duration:",
        len(mixed) / speech_sr,
        "seconds"
    )

    print(
        "Speech RMS:",
        rms(speech)
    )

    print(
        "Noise RMS:",
        rms(noise)
    )

    print(
        "Mixed RMS:",
        rms(mixed)
    )


if __name__ == "__main__":
    main()
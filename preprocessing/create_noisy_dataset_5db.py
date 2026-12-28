from pathlib import Path
import random
import shutil

import numpy as np
import soundfile as sf


INPUT_ROOT = Path("data_full_split")
OUTPUT_ROOT = Path("data_noisy_5db")
NOISE_ROOT = Path("noise_pool")

LANGUAGES = [
    "english",
    "french",
    "german",
    "spanish",
]

SPLITS = [
    "train",
    "validation",
    "test",
]

SNR_DB = 5.0
SEED = 42


def rms(signal):
    return np.sqrt(
        np.mean(signal ** 2) + 1e-12
    )


def match_noise_length(noise, target_length, rng):
    """Crop or repeat noise to match the speech length."""

    if len(noise) >= target_length:
        max_start = len(noise) - target_length

        start = rng.randint(
            0,
            max_start
        )

        return noise[
            start:start + target_length
        ]

    repeats = int(
        np.ceil(
            target_length / len(noise)
        )
    )

    repeated = np.tile(
        noise,
        repeats
    )

    # Random circular starting point
    max_start = len(repeated) - target_length

    start = rng.randint(
        0,
        max_start
    ) if max_start > 0 else 0

    return repeated[
        start:start + target_length
    ]


def mix_at_snr(speech, noise, snr_db):

    speech_rms = rms(speech)
    noise_rms = rms(noise)

    if speech_rms < 1e-8:
        raise ValueError(
            "Speech signal is nearly silent."
        )

    if noise_rms < 1e-8:
        raise ValueError(
            "Noise signal is nearly silent."
        )

    # Desired:
    # speech_rms / noise_rms_scaled = 10^(snr/20)
    desired_noise_rms = (
        speech_rms /
        (10 ** (snr_db / 20.0))
    )

    scale = (
        desired_noise_rms /
        noise_rms
    )

    scaled_noise = noise * scale

    mixed = speech + scaled_noise

    # Prevent clipping without changing the
    # relative speech/noise relationship.
    peak = np.max(
        np.abs(mixed)
    )

    if peak > 0.99:
        mixed = (
            mixed / peak * 0.99
        )

    return mixed.astype(np.float32)


def load_noise_files():

    noise_files = sorted(
        NOISE_ROOT.glob("*.wav")
    )

    if not noise_files:
        raise RuntimeError(
            "No noise files found in noise_pool."
        )

    return noise_files


def main():

    rng = random.Random(SEED)

    noise_files = load_noise_files()

    print(
        f"Found {len(noise_files)} noise files."
    )

    processed = 0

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

                output_audio = (
                    output_dir
                    / audio_path.name
                )

                output_label = (
                    output_dir
                    / audio_path.with_suffix(".npy").name
                )

                if (
                    output_audio.exists()
                    and output_label.exists()
                ):
                    print(
                        f"[{index + 1}/{len(audio_files)}] "
                        f"Already exists"
                    )
                    processed += 1
                    continue

                label_path = (
                    audio_path.with_suffix(".npy")
                )

                if not label_path.exists():
                    raise RuntimeError(
                        f"Missing label: {label_path}"
                    )

                speech, sample_rate = sf.read(
                    audio_path,
                    dtype="float32"
                )

                if speech.ndim > 1:
                    speech = np.mean(
                        speech,
                        axis=1
                    ).astype(np.float32)

                if sample_rate != 16000:
                    raise RuntimeError(
                        f"Unexpected sample rate "
                        f"{sample_rate}: "
                        f"{audio_path}"
                    )

                # Pick a random noise file
                noise_path = rng.choice(
                    noise_files
                )

                noise, noise_rate = sf.read(
                    noise_path,
                    dtype="float32"
                )

                if noise.ndim > 1:
                    noise = np.mean(
                        noise,
                        axis=1
                    ).astype(np.float32)

                if noise_rate != 16000:
                    raise RuntimeError(
                        f"Unexpected noise sample rate "
                        f"{noise_rate}: "
                        f"{noise_path}"
                    )

                noise = match_noise_length(
                    noise,
                    len(speech),
                    rng
                )

                noisy_audio = mix_at_snr(
                    speech,
                    noise,
                    SNR_DB
                )

                sf.write(
                    output_audio,
                    noisy_audio,
                    sample_rate
                )

                # Labels are unchanged.
                shutil.copy2(
                    label_path,
                    output_label
                )

                print(
                    f"[{index + 1}/{len(audio_files)}] "
                    f"{audio_path.name} | "
                    f"noise={noise_path.name}"
                )

                processed += 1

    print(
        f"\nCreated/verified noisy samples: "
        f"{processed}"
    )

    print(
        f"SNR: {SNR_DB} dB"
    )


if __name__ == "__main__":
    main()
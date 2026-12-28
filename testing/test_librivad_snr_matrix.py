from pathlib import Path

import numpy as np
import soundfile as sf


SPEECH_DIR = Path("data_full_split/test/english")
OUTPUT_ROOT = Path("testing/librivad_mixing_matrix_pilot")

NOISE_CATEGORIES = [
    "Nature_noise",
    "Office_noise",
    "Public_noise",
    "Street_noise",
    "Transport_noise",
    "City_noise",
    "Babble_noise",
    "SSN_noise",
    "Domestic_noise",
]

SNR_LEVELS = [-5, 0, 5, 10, 15, 20]
SAMPLE_RATE = 16000


def rms(signal):
    return np.sqrt(np.mean(signal ** 2) + 1e-12)


def to_mono(audio):
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    return audio.astype(np.float32)


def match_noise_length(noise, target_length):
    if len(noise) == 0:
        raise ValueError("Noise recording is empty.")

    repeats = int(np.ceil(target_length / len(noise)))

    return np.tile(noise, repeats)[:target_length]


def main():
    speech_files = sorted(SPEECH_DIR.glob("*.wav"))

    if not speech_files:
        raise FileNotFoundError(
            f"No speech recordings found in {SPEECH_DIR}"
        )

    speech_path = speech_files[0]
    label_path = speech_path.with_suffix(".npy")

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    speech, speech_sr = sf.read(
        speech_path,
        dtype="float32"
    )
    speech = to_mono(speech)

    if speech_sr != SAMPLE_RATE:
        raise ValueError(f"Unexpected speech sample rate: {speech_sr}")

    labels = np.load(label_path)

    # Expand 10 ms frame labels to waveform samples.
    expanded = np.repeat(labels == 1, 160)

    active_mask = np.zeros(len(speech), dtype=bool)
    count = min(len(speech), len(expanded))
    active_mask[:count] = expanded[:count]

    if not np.any(active_mask):
        raise ValueError("No speech-active samples in selected recording.")

    active_speech_rms = rms(speech[active_mask])

    if active_speech_rms < 1e-8:
        raise ValueError("Speech-active signal is nearly silent.")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    tested = 0

    for category in NOISE_CATEGORIES:
        noise_path = Path(category) / f"{category}_test.wav"

        noise, noise_sr = sf.read(
            noise_path,
            dtype="float32"
        )
        noise = to_mono(noise)

        if noise_sr != SAMPLE_RATE:
            raise ValueError(
                f"Unexpected sample rate in {noise_path}: {noise_sr}"
            )

        noise = match_noise_length(noise, len(speech))
        noise_rms = rms(noise)

        if noise_rms < 1e-8:
            raise ValueError(f"Noise is nearly silent: {noise_path}")

        for snr_db in SNR_LEVELS:
            # Match the requested SNR using speech-active RMS.
            scale = (
                active_speech_rms
                / (noise_rms * (10 ** (snr_db / 20)))
            )

            scaled_noise = noise * scale
            mixed = speech + scaled_noise

            measured_snr = 20 * np.log10(
                active_speech_rms / rms(scaled_noise)
            )

            # Prevent clipping with one global scale factor.
            peak = np.max(np.abs(mixed))

            if peak > 0.99:
                mixed = mixed / peak * 0.99

            output_dir = OUTPUT_ROOT / category / f"{snr_db}dB"
            output_dir.mkdir(parents=True, exist_ok=True)

            output_path = output_dir / speech_path.name

            sf.write(output_path, mixed, SAMPLE_RATE)

            print(
                f"{category:16s} | "
                f"SNR={snr_db:>3} dB | "
                f"measured={measured_snr:6.2f} dB | "
                f"peak={peak:.3f}"
            )

            tested += 1

    print("\n" + "=" * 65)
    print(f"Mixing matrix completed: {tested} cases")
    print(f"Expected cases: {len(NOISE_CATEGORIES) * len(SNR_LEVELS)}")
    print(f"Output folder: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
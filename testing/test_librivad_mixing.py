from pathlib import Path

import numpy as np
import soundfile as sf


SAMPLE_RATE = 16000
TARGET_SNR_DB = 5.0

SPEECH_DIR = Path("data_full_split/test/english")
NOISE_PATH = Path("Nature_noise/Nature_noise_test.wav")

OUTPUT_PATH = Path("testing/librivad_mixing_pilot.wav")


def rms(signal):
    return np.sqrt(np.mean(signal ** 2) + 1e-12)


def to_mono(audio):
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    return audio.astype(np.float32)


def main():
    speech_files = sorted(SPEECH_DIR.glob("*.wav"))

    if not speech_files:
        raise FileNotFoundError(
            f"No speech files found in {SPEECH_DIR}"
        )

    speech_path = speech_files[0]
    label_path = speech_path.with_suffix(".npy")

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    speech, sr = sf.read(speech_path, dtype="float32")
    speech = to_mono(speech)

    noise, noise_sr = sf.read(NOISE_PATH, dtype="float32")
    noise = to_mono(noise)

    if sr != SAMPLE_RATE or noise_sr != SAMPLE_RATE:
        raise ValueError(
            f"Expected 16000 Hz. Speech={sr}, noise={noise_sr}"
        )

    if len(noise) == 0:
        raise ValueError("Noise recording is empty.")

    labels = np.load(label_path)

    # Each label represents approximately 10 ms.
    samples_per_frame = round(sr * 0.01)
    expanded_labels = np.repeat(
        labels == 1,
        samples_per_frame
    )

    # Select samples labelled as speech.
    active_mask = np.zeros(len(speech), dtype=bool)
    count = min(len(speech), len(expanded_labels))
    active_mask[:count] = expanded_labels[:count]

    active_speech = speech[active_mask]

    if len(active_speech) == 0:
        raise ValueError("No speech-labelled samples found.")

    # Repeat the noise if it is shorter than the speech.
    repeats = int(np.ceil(len(speech) / len(noise)))
    noise = np.tile(noise, repeats)[:len(speech)]

    speech_rms = rms(active_speech)
    noise_rms = rms(noise)

    if speech_rms < 1e-8 or noise_rms < 1e-8:
        raise ValueError("Speech or noise is nearly silent.")

    # Scale noise to the target SNR.
    noise_scale = (
        speech_rms
        / (noise_rms * 10 ** (TARGET_SNR_DB / 20))
    )

    scaled_noise = noise * noise_scale
    mixed = speech + scaled_noise

    # Prevent clipping while preserving the relative SNR.
    peak = np.max(np.abs(mixed))

    if peak > 0.99:
        mixed = mixed / peak * 0.99

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sf.write(OUTPUT_PATH, mixed, sr)

    measured_snr = 20 * np.log10(
        speech_rms / rms(scaled_noise)
    )

    print("LibriVAD-style mixing pilot")
    print("-" * 40)
    print("Speech:", speech_path.name)
    print("Noise:", NOISE_PATH)
    print(f"Target SNR: {TARGET_SNR_DB:.1f} dB")
    print(f"Measured nominal SNR: {measured_snr:.2f} dB")
    print(f"Duration: {len(speech) / sr:.2f} seconds")
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main() 
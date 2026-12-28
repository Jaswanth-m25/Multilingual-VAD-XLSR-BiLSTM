import numpy as np
import soundfile as sf
import torch

from pathlib import Path
from transformers import AutoFeatureExtractor, Wav2Vec2Model


MODEL_NAME = "facebook/wav2vec2-xls-r-300m"

# Pick one actual training file
audio_path = next(
    Path("data_split/train/english").glob("*.wav")
)

label_path = audio_path.with_suffix(".npy")


# --------------------------------------------------
# Load audio and original 10-ms labels
# --------------------------------------------------

audio, sample_rate = sf.read(
    audio_path,
    dtype="float32"
)

labels_10ms = np.load(label_path)

duration = len(audio) / sample_rate

print("Audio:", audio_path)
print("Duration:", duration)
print("Original label count:", len(labels_10ms))


# --------------------------------------------------
# Load XLS-R
# --------------------------------------------------

print("\nLoading XLS-R...")

feature_extractor = AutoFeatureExtractor.from_pretrained(
    MODEL_NAME
)

model = Wav2Vec2Model.from_pretrained(
    MODEL_NAME
)

model.eval()


# --------------------------------------------------
# Extract XLS-R features
# --------------------------------------------------

inputs = feature_extractor(
    audio,
    sampling_rate=sample_rate,
    return_tensors="pt"
)

with torch.no_grad():
    outputs = model(
        input_values=inputs.input_values
    )

features = outputs.last_hidden_state

num_xlsr_steps = features.shape[1]

print("\nXLS-R feature shape:")
print(features.shape)

print("XLS-R time steps:", num_xlsr_steps)
print("Feature dimension:", features.shape[2])


# --------------------------------------------------
# Align 10-ms labels to XLS-R time steps
# --------------------------------------------------

def align_labels(
    original_labels,
    num_target_steps
):
    """
    Convert the original 10-ms labels to the
    number of time steps produced by XLS-R.

    Majority vote:
    if more than half of the original labels
    inside a target interval are speech,
    target label = 1.
    """

    original_count = len(original_labels)

    aligned = np.zeros(
        num_target_steps,
        dtype=np.int64
    )

    for i in range(num_target_steps):

        start = int(
            np.floor(
                i * original_count / num_target_steps
            )
        )

        end = int(
            np.floor(
                (i + 1) * original_count / num_target_steps
            )
        )

        if end <= start:
            end = start + 1

        segment = original_labels[start:end]

        # Majority voting
        aligned[i] = int(
            np.mean(segment) >= 0.5
        )

    return aligned


aligned_labels = align_labels(
    labels_10ms,
    num_xlsr_steps
)


# --------------------------------------------------
# Results
# --------------------------------------------------

print("\nAlignment results")
print("-----------------")

print(
    "Original labels:",
    len(labels_10ms)
)

print(
    "XLS-R steps:",
    num_xlsr_steps
)

print(
    "Aligned labels:",
    len(aligned_labels)
)

print(
    "XLS-R features:",
    features.shape
)

print(
    "Aligned labels shape:",
    aligned_labels.shape
)

print(
    "\nOriginal speech percentage:",
    f"{100 * np.mean(labels_10ms):.2f}%"
)

print(
    "Aligned speech percentage:",
    f"{100 * np.mean(aligned_labels):.2f}%"
)

print(
    "\nFirst 30 aligned labels:"
)

print(aligned_labels[:30])

print(
    "\nUnique labels:"
)

print(
    np.unique(
        aligned_labels,
        return_counts=True
    )
)
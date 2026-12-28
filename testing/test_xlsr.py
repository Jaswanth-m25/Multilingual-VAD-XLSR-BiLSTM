import torch
import soundfile as sf
from pathlib import Path
from transformers import AutoFeatureExtractor, Wav2Vec2Model


MODEL_NAME = "facebook/wav2vec2-xls-r-300m"

AUDIO_PATH = next(
    Path("data_split/train/english").glob("*.wav")
)

print("Loading XLS-R...")

feature_extractor = AutoFeatureExtractor.from_pretrained(
    MODEL_NAME
)

model = Wav2Vec2Model.from_pretrained(
    MODEL_NAME
)

model.eval()

print("XLS-R loaded successfully!")

# -----------------------------------
# Load audio
# -----------------------------------

audio, sample_rate = sf.read(
    AUDIO_PATH,
    dtype="float32"
)

print("\nAudio information")
print("-----------------")
print("Sample rate:", sample_rate)
print("Samples:", len(audio))
print("Duration:", len(audio) / sample_rate, "seconds")

# -----------------------------------
# Prepare input
# -----------------------------------

inputs = feature_extractor(
    audio,
    sampling_rate=sample_rate,
    return_tensors="pt"
)

# -----------------------------------
# Extract XLS-R features
# -----------------------------------

with torch.no_grad():

    outputs = model(
        input_values=inputs.input_values
    )

features = outputs.last_hidden_state

# -----------------------------------
# Print results
# -----------------------------------

print("\nXLS-R output")
print("------------")
print("Shape:", features.shape)

print(
    "Number of time steps:",
    features.shape[1]
)

print(
    "Feature dimension:",
    features.shape[2]
)
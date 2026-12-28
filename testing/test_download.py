import requests
import soundfile as sf
import io
import numpy as np

DATASET = "AAdonis/multilingual_audio_alignments"

url = "https://datasets-server.huggingface.co/rows"

params = {
    "dataset": DATASET,
    "config": "english",
    "split": "train",
    "offset": 0,
    "length": 1
}

print("Getting sample...")

response = requests.get(url, params=params, timeout=60)
response.raise_for_status()

row = response.json()["rows"][0]["row"]

# -----------------------------
# Download audio
# -----------------------------
audio_url = row["audio"][0]["src"]

print("Downloading audio...")

audio_response = requests.get(audio_url, timeout=60)
audio_response.raise_for_status()

audio, sample_rate = sf.read(
    io.BytesIO(audio_response.content),
    dtype="float32"
)

duration = len(audio) / sample_rate

print("\nAudio information")
print("-----------------")
print("Sample rate:", sample_rate)
print("Samples:", len(audio))
print("Duration:", duration, "seconds")

# -----------------------------
# Generate VAD labels
# -----------------------------
FRAME_DURATION = 0.010  # 10 ms

num_frames = int(np.ceil(duration / FRAME_DURATION))

labels = np.zeros(num_frames, dtype=np.int8)

# Word-level speech intervals
for word in row["words"]:

    start = float(word["start"])
    end = float(word["end"])

    start_frame = int(np.floor(start / FRAME_DURATION))
    end_frame = int(np.ceil(end / FRAME_DURATION))

    labels[start_frame:end_frame] = 1

# -----------------------------
# Print results
# -----------------------------
speech_frames = np.sum(labels == 1)
non_speech_frames = np.sum(labels == 0)

print("\nVAD label information")
print("---------------------")
print("Total frames:", num_frames)
print("Speech frames:", speech_frames)
print("Non-speech frames:", non_speech_frames)

print("\nFirst 30 labels:")
print(labels[:30])

# Find transitions
print("\nSpeech regions:")

in_speech = False
start_time = None

for i, label in enumerate(labels):

    time = i * FRAME_DURATION

    if label == 1 and not in_speech:
        start_time = time
        in_speech = True

    elif label == 0 and in_speech:
        print(
            f"{start_time:.2f}s -> {time:.2f}s"
        )
        in_speech = False

if in_speech:
    print(
        f"{start_time:.2f}s -> "
        f"{num_frames * FRAME_DURATION:.2f}s"
    )
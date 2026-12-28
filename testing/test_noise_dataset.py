import io
import requests
import soundfile as sf


DATASET = "corypaik/musan"

url = "https://datasets-server.huggingface.co/rows"

params = {
    "dataset": DATASET,
    "config": "noise",
    "split": "train",
    "offset": 0,
    "length": 1
}

print("Getting one noise sample...")

response = requests.get(
    url,
    params=params,
    timeout=60
)

print("Status code:", response.status_code)

response.raise_for_status()

row = response.json()["rows"][0]["row"]

print("\nAvailable fields:")
print(row.keys())

print("\nLabel:")
print(row["label"])

print("\nSource:")
print(row["source"])

audio_url = row["audio"][0]["src"]

print("\nDownloading noise audio...")

audio_response = requests.get(
    audio_url,
    timeout=60
)

audio_response.raise_for_status()

audio, sample_rate = sf.read(
    io.BytesIO(audio_response.content),
    dtype="float32"
)

print("\nNoise audio information")
print("-----------------------")
print("Sample rate:", sample_rate)
print("Shape:", audio.shape)
print(
    "Duration:",
    len(audio) / sample_rate,
    "seconds"
)
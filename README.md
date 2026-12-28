\# Multilingual Voice Activity Detection Using XLS-R and BiLSTM



A multilingual deep learning-based Voice Activity Detection (VAD) system that identifies speech and non-speech regions in audio recordings using pretrained XLS-R representations and a Bidirectional LSTM classifier.



The project investigates multilingual speech detection, environmental noise robustness, noise adaptation, language-specific transfer learning, zero-shot cross-lingual generalization, and few-shot adaptation.



\## Key Highlights



\- Supports English, French, German, and Spanish.

\- Uses pretrained XLS-R-300M speech representations.

\- Achieves 97.64% F1-score on clean multilingual test data.

\- Improves unseen-noise F1-score by 15.98 percentage points at -5 dB SNR through noise adaptation.

\- Achieves an average zero-shot cross-lingual F1-score of 97.20%.

\- Conducts 12 directed cross-lingual evaluations.

\- Conducts 60 target-language adaptation experiments.

\- Includes additional LibriVAD evaluation scripts and results.



\## Model Architecture



```text

Input Audio

&#x20;    |

Audio Preprocessing (16 kHz, Mono)

&#x20;    |

Pretrained XLS-R-300M (Frozen)

&#x20;    |

1024-Dimensional Temporal Features

&#x20;    |

Two-Layer Bidirectional LSTM

&#x20;    |

Linear Classification Layer

&#x20;    |

Speech / Non-Speech Prediction

```



\### Model Configuration



| Component | Configuration |

|---|---|

| Feature Extractor | facebook/wav2vec2-xls-r-300m |

| Feature Dimension | 1024 |

| Classifier | Bidirectional LSTM |

| LSTM Layers | 2 |

| Hidden Dimension | 128 per direction |

| Dropout | 0.3 |

| Output Classes | 2 |

| Loss Function | Weighted Cross-Entropy |

| Optimizer | AdamW |



\## Dataset



The primary multilingual dataset is obtained from Hugging Face:



\[AAdonis/multilingual\_audio\_alignments](https://huggingface.co/datasets/AAdonis/multilingual\_audio\_alignments)



| Language | Training | Validation | Testing | Total |

|---|---:|---:|---:|---:|

| English | 350 | 75 | 75 | 500 |

| French | 350 | 75 | 75 | 500 |

| German | 350 | 75 | 75 | 500 |

| Spanish | 350 | 75 | 75 | 500 |

| Total | 1400 | 300 | 300 | 2000 |



Speech and non-speech labels are generated from word-level alignment timestamps at a 10 ms resolution and aligned with the XLS-R feature sequence.



These labels are alignment-derived rather than manually annotated VAD ground truth.



\## Experimental Methodology



\### 1. Multilingual Baseline



A multilingual BiLSTM classifier is trained using frozen XLS-R features extracted from clean audio recordings across four languages.



\### 2. Noise Robustness



The baseline model is evaluated under nine environmental noise categories at six Signal-to-Noise Ratio (SNR) levels.



Seen noise categories:



\- Nature

\- Office

\- Public

\- Street

\- Transport

\- City



Unseen noise categories:



\- Babble

\- Speech-Shaped Noise (SSN)

\- Domestic



SNR levels: -5, 0, 5, 10, 15, and 20 dB.



\### 3. Noise Adaptation



The pretrained multilingual VAD classifier is further trained using a combination of clean and noise-augmented training samples.



The XLS-R feature extractor remains frozen.



\### 4. Language-Specific Transfer Learning



The multilingual baseline model is independently fine-tuned for each target language to investigate the benefits of language-specific adaptation.



\### 5. Zero-Shot Cross-Lingual Learning



The VAD classifier is trained using labeled data from a source language and directly evaluated on a different target language without target-language VAD training data.



The pretrained XLS-R encoder itself is multilingual.



\### 6. Few-Shot Cross-Lingual Adaptation



Source-language VAD checkpoints are adapted using different proportions of labeled target-language training data.



| Target Training Data | Audio Samples |

|---|---:|

| 5% | 18 |

| 10% | 35 |

| 25% | 88 |

| 50% | 175 |

| 100% | 350 |



A total of 60 adaptation experiments are conducted across 12 directed language pairs and five training-data proportions.



The 100% setting represents full target-language adaptation.



\## Experimental Results



\### Clean Multilingual Baseline



| Metric | Score |

|---|---:|

| Accuracy | 96.12% |

| Precision | 98.06% |

| Recall | 97.22% |

| F1-Score | 97.64% |



\### Noise Adaptation Results



Unseen-noise evaluation:



| SNR | Baseline F1 | Adapted F1 | Improvement |

|---|---:|---:|---:|

| -5 dB | 76.15% | 92.13% | +15.98 pp |

| 0 dB | 91.77% | 95.16% | +3.39 pp |

| 5 dB | 94.98% | 96.46% | +1.48 pp |

| 10 dB | 96.20% | 97.07% | +0.87 pp |

| 15 dB | 96.74% | 97.30% | +0.56 pp |

| 20 dB | 97.05% | 97.46% | +0.41 pp |



Noise adaptation substantially improves performance under severe noise conditions.



\### Language-Specific Transfer Learning



| Language | Baseline F1 | Fine-Tuned F1 | Change |

|---|---:|---:|---:|

| English | 98.04% | 98.21% | +0.17 pp |

| French | 96.91% | 96.87% | -0.04 pp |

| German | 97.61% | 97.25% | -0.36 pp |

| Spanish | 97.76% | 98.40% | +0.64 pp |



Language-specific adaptation improves performance for English and Spanish, while French and German show slight decreases.



\### Zero-Shot Cross-Lingual Results



Rows represent source languages and columns represent target languages.



| Source / Target | English | French | German | Spanish |

|---|---:|---:|---:|---:|

| English | - | 96.38% | 97.62% | 97.53% |

| French | 98.00% | - | 97.66% | 97.92% |

| German | 97.94% | 96.75% | - | 97.16% |

| Spanish | 97.01% | 94.86% | 97.53% | - |



\- Average cross-lingual F1-score: 97.20%

\- Best language pair: French to English (98.00%)

\- Lowest language pair: Spanish to French (94.86%)



\### Few-Shot Adaptation Results



| Target Training Data | Average F1 Improvement |

|---|---:|

| 5% | +0.12 pp |

| 10% | +0.19 pp |

| 25% | +0.39 pp |

| 50% | +0.44 pp |

| 100% | +0.59 pp |



\- Total experiments: 60

\- Improved experiments: 42 out of 60

\- Average improvement: +0.35 percentage points

\- Maximum improvement: +1.62 percentage points



\## Technology Stack



\- Python

\- PyTorch

\- Hugging Face Transformers

\- Hugging Face Datasets

\- XLS-R / Wav2Vec2

\- Bidirectional LSTM

\- NumPy

\- Pandas

\- SoundFile



\## Repository Structure



```text

Multilingual-VAD-XLSR-BiLSTM/

|

|-- models/

|   |-- vad\_model.py

|   |-- checkpoints/

|       |-- cross\_lingual/

|       |-- few\_shot/

|

|-- preprocessing/

|-- training/

|-- testing/

|-- results/

|-- requirements.txt

|-- requirements-lock.txt

|-- .gitignore

|-- README.md

```



\## Installation



Development environment: Python 3.14.7.



Clone the repository:



```bash

git clone https://github.com/YOUR\_USERNAME/Multilingual-VAD-XLSR-BiLSTM.git

cd Multilingual-VAD-XLSR-BiLSTM

```



Create a virtual environment:



```bash

python -m venv .venv

```



Activate the environment on Windows PowerShell:



```powershell

.\\.venv\\Scripts\\Activate.ps1

```



For Linux or WSL:



```bash

source .venv/bin/activate

```



Install dependencies:



```bash

python -m pip install -r requirements.txt

```



The original development environment package versions are recorded in requirements-lock.txt.



\## Execution Workflow



The following scripts represent the main experimental workflow. Dataset paths, script arguments, and required checkpoints should be configured before execution.



\### Dataset Preparation



```bash

python -m preprocessing.download\_multilingual

python -m preprocessing.download\_additional

python -m preprocessing.split\_full\_dataset

```



\### XLS-R Feature Extraction



```bash

python -m preprocessing.extract\_xlsr\_features\_full

```



\### Multilingual Baseline Training



```bash

python -m training.train\_full

```



\### Baseline Evaluation



```bash

python -m testing.test\_multilingual\_vad\_full

```



\### Noise Dataset Preparation



```bash

python -m preprocessing.download\_noise\_pool

python -m preprocessing.create\_noisy\_dataset

python -m preprocessing.extract\_xlsr\_features\_noisy

```



\### Noise Adaptation



```bash

python -m training.train\_noise\_adapted

python -m testing.test\_noise\_adapted

```



\### Language-Specific Transfer Learning



```bash

python -m training.transfer\_language

```



\### Zero-Shot Cross-Lingual Experiments



```bash

python -m training.run\_all\_cross\_lingual

```



\### Few-Shot Adaptation Experiments



```bash

python -m training.run\_all\_few\_shot

```



\## Data and Model Availability



Raw audio datasets, environmental noise recordings, extracted XLS-R features, and trained model weights are excluded from this repository due to their storage requirements.



Preprocessing, training, and evaluation scripts are provided along with experimental CSV results.



The required datasets and model checkpoints must be downloaded or regenerated before running the corresponding experiments.



\## Limitations



\- The primary dataset contains four languages.

\- Speech labels are derived from word-level alignments.

\- The XLS-R encoder remains frozen during VAD training.

\- Language-specific and few-shot adaptation do not improve every experiment.

\- Real-time inference performance has not been established.



\## Future Work



\- Extend the system to additional languages.

\- Evaluate using manually annotated VAD datasets.

\- Explore partial fine-tuning of the XLS-R encoder.

\- Develop real-time speech activity detection.

\- Investigate additional environmental noise conditions.

\- Explore lightweight deployment on edge devices.



\## Applications



\- Automatic Speech Recognition preprocessing

\- Multilingual speech processing

\- Speech segmentation

\- Voice assistants

\- Audio transcription pipelines

\- Noise-robust speech detection



\## Author



Medisetti Jaswanth



Academic Research Project in Multilingual Speech Processing and Deep Learning.



\## Acknowledgements



\- Meta AI for the pretrained XLS-R model.

\- Hugging Face for pretrained models and dataset infrastructure.

\- Contributors to the multilingual audio alignment dataset.




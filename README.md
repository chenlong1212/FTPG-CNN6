# 🐟 Fish Feeding Intensity Recognition in Aquaculture

[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-1.13-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## Based on MFCC and an Improved CNN Model

This repository contains the source code, trained model, and data description for the paper:

Fish Feeding Intensity Recognition in Aquaculture Based on MFCC and an Improved CNN

The project proposes an improved CNN architecture combined with Mel-Frequency Cepstral Coefficients (MFCC) features to recognize fish-group feeding intensity levels from underwater audio signals.

## 📁 Repository Structure

``` text
FishFeedingRecognition/
├── src/                     # Core Python source code
│   ├── datasets/            # Dataset loader
│   │   └── AudioDataset.py
│   ├── models/              # Model definitions
│   │   ├── Cnn6.py
│   │   ├── Test.py
│   │   └── ... other models
│   └── train.py             # Training script
├── scripts/                 # Utility scripts (preprocessing, inference, benchmarking)
├── dataset/                 # Example/demo dataset
├── results/                 # Training outputs
│   ├── logs/                 # Training logs (CSV)
│   ├── figures/
│   └── checkpoints/             # Trained model checkpoints
├── requirements.txt
├── README.md
└── LICENSE
```

## 📦 Environment Setup

### 1. Create environment

```bash
conda create -n fishfeed python=3.10
conda activate fishfeed
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Installed Packages

The environment includes the following packages:

- `numpy`
- `scipy`
- `librosa`
- `torch`
- `torchvision`
- `matplotlib`
- `pandas`
- `torchaudio`
- `scikit-learn`

## 🎧 MFCC Feature Extraction

The MFCC extractor follows the standard process:

1. Framing & windowing
2. STFT
3. Power Spectrum
4. Spectrogram
5. Mel Spectrogram
6. MFCC

All these steps are **integrated inside the neural network**.  
You only need to provide **raw `.wav` audio files**, and the model will perform MFCC extraction automatically during the forward pass.No external MFCC extraction script is required.

## 🐟 Model Training

The training script is located at:

```bash
src/train.py
```

It supports dataset loading, stratified splitting, MFCC-integrated model training, metric logging, learning-rate scheduling, FLOPs analysis, and automatic CSV/model saving.

## 📌 Run Training

```bash
python src/train.py \
    --dataset dataset/ \
    --epochs 100 \
    --batch_size 16 \
    --model Test \
    --save CNN6 \
    --feature mfcc \
```

## 💾 Result Saving

Automatically saved to:

```bash
save_csv/<save>.csv
```

CSV columns:

```bash
Epoch | Train Loss | Train Acc | Test Loss | Test Acc |
Precision (3 classes) | Recall (3 classes) | F1 (3 classes) | Epoch Time
```

### Model Weights → .pth

Saved to:

```bash
save_pth/<save>.pth
```

## Example Console Output

```bash
Epoch 1/100, Train Loss: 1.0421, Train Accuracy: 68.23%, 
Test Loss: 0.8921, Test Accuracy: 72.50%, 
Epoch Time: 11.42 seconds
```

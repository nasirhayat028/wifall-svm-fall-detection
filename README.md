# WiFall SVM

Offline WiFi CSI-based binary human fall detection using Support Vector Machines (SVM).

## Repository structure

```text
dataset/WiFall/   # WiFall CSI dataset
model/            # Dataset loading, preprocessing, feature extraction, splits, SVM training, and evaluation
```

Fall is the positive class (`1`); Jump, sit, stand, and walk are the non-fall
class (`0`).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

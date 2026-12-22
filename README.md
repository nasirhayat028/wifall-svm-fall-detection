# WiFall SVM Model Repository

This repository retains the original WiFall dataset, 30 trained LOPO Phase 6
SVM artifacts, the minimum preprocessing and model-loading code, and
configuration metadata required to reproduce and use the saved models.

## Retained structure

```text
WiFall/
outputs/phase6/full/
src/wifall_svm/
scripts/
tests/
config/project.toml.example
```

Fall is the positive class (`1`); Jump, sit, stand, and walk are the non-fall
class (`0`). The 30 artifacts comprise three configurations across 10 LOPO
outer folds:

- LinearSVC on 104 raw CSI values
- LinearSVC on 16 statistical packet features
- Nyström approximate RBF on 16 statistical packet features

LOPO fold models are held-out evaluation artifacts, not a universal deployment
model. No calibrated probability interface is available.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Loading an artifact

```python
import joblib

artifact = joblib.load(
    "outputs/phase6/full/models/"
    "outer_01_ID0_linear_raw.joblib"
)
pipeline = artifact["pipeline"]
```

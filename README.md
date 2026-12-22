# WiFi CSI-Based Human Fall Detection Using SVM

This repository implements an individual machine-learning semester project for binary fall detection from recorded WiFi Channel State Information (CSI). The project is based on the WiFall dataset in `WiFall/`.

Fall is the positive class. Jump, walk, stand, and sit are non-fall classes.

## Development status

Phases 1–8 are implemented. The complete individual semester-project report is under `report/`.

## Environment setup

Ubuntu/Linux and Python 3.11–3.14 are supported.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

The pinned dependencies are:

- NumPy 2.5.5
- Pandas 3.1.2
- Scikit-learn 1.10.0
- Matplotlib 3.11.2
- pytest 9.2.0

## Project structure

```text
config/                 Example project configuration
outputs/figures/        Experiment figures
outputs/metrics/        Experiment metrics
report/                 Report and presentation source
scripts/                Project validation scripts
src/wifall_svm/         Future implementation package
tests/                  Project tests
WiFall/                 Original read-only dataset
```

## Configuration

Copy `config/project.toml.example` to `config/project.toml` and adjust it only if needed. The template contains the dataset path, output paths, random seed, and binary class names.

Do not modify or move files inside `WiFall/`.

## Phase 1 validation

Run:

```bash
python scripts/validate_phase1.py
python -m pytest
```

These checks verify the project structure and that 928 CSV files remain available under `WiFall/`. They do not load, transform, or train on the dataset.

## Phase 2 dataset inspection

Run:

```bash
.venv/bin/python -m scripts.inspect_dataset
```

This read-only command discovers all CSV recordings and writes:

- `outputs/dataset_inspection.json`
- `outputs/dataset_inspection.md`

## Phase 3 split design

Run:

```bash
.venv/bin/python -m scripts.design_splits
```

This read-only command prepares binary labels, participant/activity tables, and
participant-aware split comparisons. It writes:

- `outputs/split_design.json`
- `outputs/split_design.md`

## Phase 4 CSI preprocessing investigation

Run:

```bash
.venv/bin/python -m scripts.analyze_preprocessing
```

This command produces raw CSI and timestamp diagnostics plus a configurable
50-packet/25-packet window prototype:

- `outputs/preprocessing_analysis.json`
- `outputs/preprocessing_analysis.md`

## Phase 5 feature extraction

Run:

```bash
.venv/bin/python -m scripts.analyze_features
```

This command analyzes raw packet, packet-statistical, and window-statistical
representations and writes:

- `outputs/feature_analysis.json`
- `outputs/feature_analysis.md`

## Phase 6 SVM training

Run the bounded Phase 6 implementation:

```bash
.venv/bin/python -m scripts.train_svm_phase6
```

It uses LOPO outer folds, participant GroupKFold inner tuning, train-only
scaling, LinearSVC baselines, and Nyström-approximate RBF. Exact RBF `SVC`
is intentionally not launched on the full packet dataset.

## Phase 7 independent evaluation

Run:

```bash
.venv/bin/python -m scripts.evaluate_models
```

The command loads the saved Phase 6 artifacts and evaluates them only on their
corresponding held-out LOPO participants. It writes metrics, predictions,
recording aggregates, and confusion matrices under `outputs/phase7/`.

## Phase 8 visualization and error analysis

Run:

```bash
.venv/bin/python -m scripts.visualize_results
.venv/bin/python -m scripts.analyze_errors
```

These commands derive charts and error tables only from existing Phase 7
predictions. They do not retrain, retune, or change thresholds.

## Phase 9 individual report

The editable Markdown report is at:

- `report/semester_project_report.md`

Citation and provenance gaps are listed at:

- `report/factual_citation_gaps.md`

## Phase 10 presentation and submission

Generate the presentation:

```bash
.venv/bin/python -m scripts.create_presentation
```

Phase 10 deliverables:

- `presentation.pptx`
- `presentation_guide.md`
- `submission_checklist.md`

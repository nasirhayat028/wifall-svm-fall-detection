# Nasir Hayat | CS463 | Submission checklist

## Required deliverables

- [x] Source code under `src/wifall_svm/`
- [x] Tests under `tests/`
- [x] Environment configuration: `pyproject.toml`, `requirements.txt`
- [x] Project setup and reproduction instructions: `README.md`
- [x] Final individual report: `report/semester_project_report.md`
- [x] Citation and factual-gap register: `report/factual_citation_gaps.md`
- [x] Presentation: `presentation.pptx`
- [x] Presentation guide: `presentation_guide.md`
- [x] Dataset inspection report
- [x] Split-design report
- [x] Preprocessing report
- [x] Feature report
- [x] SVM training report and 30 model artifacts
- [x] Evaluation report and JSON
- [x] Packet and recording prediction CSV files
- [x] Phase 8 visualization analysis and 10 figures
- [x] Nasir Hayat named on the PDF report and in the presentation guide
- [ ] Roll number if required by the university
- [ ] Supervisor name and university/submission details, if required
- [ ] Official report template/citation-style conformity, if separately provided
- [ ] Final dataset provenance and redistribution/licensing confirmation

## Integrity checks

- [x] Raw `WiFall/` dataset is not modified.
- [x] 928 recordings remain present.
- [x] 232,941 packet rows were evaluated.
- [x] All 10 participant folders are represented in predictions.
- [x] Phase 7 no-retraining/no-retune implementation is present.
- [x] Phase 8 uses existing predictions only.
- [x] 38 original automated tests passed. The new recording-level validation also passed.
- [x] Full repository tests and packaged results checks.
- [x] Rendered all 19 slides with LibreOffice and reviewed the preview.

## Reproduction commands

Create environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

Run tests:

```bash
.venv/bin/python -m pytest
```

Run Phase 10 presentation generation:

```bash
.venv/bin/python -m scripts.create_presentation
```

Regenerate reports and phase artifacts where desired:

```bash
.venv/bin/python -m scripts.inspect_dataset
.venv/bin/python -m scripts.design_splits
.venv/bin/python -m scripts.analyze_preprocessing
.venv/bin/python -m scripts.analyze_features
.venv/bin/python -m scripts.train_svm_phase6
.venv/bin/python -m scripts.evaluate_models
.venv/bin/python -m scripts.visualize_results
.venv/bin/python -m scripts.analyze_errors
.venv/bin/python -m scripts.audit_report
```

## Raw dataset policy

Do not include the entire `WiFall/` directory unless the university explicitly requires it. Package source code, reports, metrics, predictions, figures, model artifacts, and reproduction instructions instead.

## Items to confirm

1. Exact dataset download origin/license is unverified.
2. Physical interpretation of the 104 CSI values is undocumented.
3. Roll number, institution and supervisor details remain unconfirmed.
4. Separate university report or presentation templates may require manual formatting.

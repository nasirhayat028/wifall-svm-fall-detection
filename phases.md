# WiFi CSI-Based Human Fall Detection Using SVM: Development Roadmap

## Project Evidence and Scope

### Official academic requirements

The PDF is `Semester Project.pdf`; the prompt refers to it as `Semester Requirements.pdf`, but no differently named requirements file exists in the workspace. The PDF defines:

- use a problem from the existing FYP;
- implement an individual ML or expert-system algorithm rather than the FYP's complete group solution;
- choose an appropriate algorithm;
- use a suitable dataset or knowledge base;
- test and evaluate the implementation with suitable measures;
- submit an individual report, source code, results, and presentation.

The document's title is "Individual Implementation of a Machine Learning or Expert System Algorithm Based on Your Final Year Project (FYP) Idea." It explicitly mentions SVM among acceptable algorithms and gives a submission deadline of 21 December 2026. It does not specify a report template, word count, citation style, notebook format, exact train/test split, or mandatory metrics beyond "suitable evaluation measures." Those items must be decided within the project and documented, not invented as university requirements.

### Actual dataset findings

- The dataset is organized by 10 participant folders: `ID0` through `ID9`.
- Participant folders contain `Jump`, `fall`, `sit`, `stand`, and `walk` directories.
- Folder names are the recording-level activity labels; `taget` is the label repeated inside each CSV.
- The dataset contains 928 CSV recording files and 232,941 CSI packet rows.
- Every file is a time series of packets. Recording lengths range from 184 to 285 packets.
- Every packet row has 28 columns and no missing values in the sampled whole-dataset check.
- The `data` field contains a parsed 104-element numeric CSI vector in every row. No malformed or unexpected vector length was found.
- The `type` column is consistently `CSI_DATA`.
- Participant `ID2` is overrepresented (640 files), while the other nine participants have 32 files each.
- Across all packet rows, labels are `Jump: 29,387`, `fall: 116,636`, `walk: 29,808`, `stand: 28,346`, and `sit: 28,764`.
- The binary fall/non-fall recording counts are nearly balanced: 464 fall files and 464 non-fall files.
- Binary packet-row counts are also nearly balanced: 116,636 fall rows and 116,305 non-fall rows.

### Dataset fit

The dataset is suitable for an independently implemented binary SVM project because it contains labeled, recorded CSI time series for falls and four non-fall activities. The CSI arrays must be parsed and converted into per-recording features or fixed-size windows before training. The most important validity concern is participant dependence: `ID2` dominates the collection and packet rows from the same recording must not leak between folds. Evaluation should therefore use participant-aware, recording-aware splits.

## Status Legend

- `NOT STARTED`: no implementation work has begun.
- `IN PROGRESS`: work is active.
- `DONE`: implementation and recorded validation evidence exist.
- `BLOCKED`: required input or decision is unavailable.

## Phase 1 - Project and Reproducible Environment Setup

**Status:** `DONE`

**Objective:**  
Create a documented, reproducible Python project structure and pin the tools needed for implementation.

**Why this phase is necessary:**  
The project must be individually executable, auditable, and easy to submit. A clean environment avoids accidental dataset changes and makes report results reproducible.

**Tasks:**
1. Create a conventional project layout for source code, notebooks or scripts, tests, processed outputs, figures, and the report.
2. Add a Python environment manifest and dependency lock or exact version list.
3. Add a README with setup, execution, and output instructions.
4. Add configuration for random seed, paths, and experiment defaults.
5. Confirm `phases.md` is the roadmap and add no model code in this phase.

**Expected inputs:**  
Workspace directory, Ubuntu environment, available Python, confirmed `WiFall/` dataset location.

**Expected outputs:**  
Project folders, environment manifest, README, configuration template, and baseline validation commands.

**Tools or libraries:**  
Python, NumPy, Pandas, Scikit-learn, Matplotlib, pytest or unittest, Jupyter Notebook (optional), Git or ZIP submission packaging.

**Validation and testing criteria:**
- A fresh environment can install dependencies successfully.
- A single documented command confirms project structure and dataset availability.
- No dataset file is modified.
- No ML training or fake result is produced.

**Conditions before moving to the next phase:**
- Project structure and setup instructions are complete.
- Dependency versions are reproducible.
- The roadmap's scope and status are recorded.

**Actual Phase 1 progress:**
- Created `pyproject.toml`, `requirements.txt`, `README.md`, `.gitignore`, and `config/project.toml.example`.
- Created `src/wifall_svm/` as an implementation package skeleton.
- Created `scripts/validate_phase1.py` for read-only project and dataset availability checks.
- Created `tests/test_phase1.py` for project structure and dataset availability tests.
- Created `outputs/figures/`, `outputs/metrics/`, and `report/` for later phase artifacts.
- Installed dependencies successfully in a fresh `.venv` environment using Python 3.14.4.
- Confirmed installed package versions: NumPy 2.5.5, Pandas 3.1.2, Scikit-learn 1.10.0, Matplotlib 3.11.2, and pytest 9.2.0.
- `scripts/validate_phase1.py`: passed with 928 dataset CSV files and no missing project paths.
- `python -m pytest`: passed with 3 tests.
- No SVM, scaling, data loading, preprocessing, training, or evaluation implementation was added.
- A full file manifest and checksum comparison confirmed `WiFall/` was unchanged.
- Unresolved item: no Phase 1 acceptance issue remains. Phase 2 is not started and requires explicit approval.

## Phase 2 - Dataset Loading and Inspection

**Status:** `DONE`

**Objective:**  
Implement a read-only loader that discovers every recording and exposes its schema, participant, activity label, packet count, CSI vector, timestamps, and metadata.

**Why this phase is necessary:**  
The raw CSV layout determines how labels and time series must be represented. This phase turns the inspected structure into a validated, reusable data interface.

**Tasks:**
1. Recursively discover CSV files by participant and activity folder.
2. Parse and validate the folder label against the `taget` column.
3. Parse the `data` field into a numeric 104-element representation.
4. Determine whether the 104 values represent real/imaginary pairs, amplitudes, or an already flattened CSI representation from the captured format.
5. Preserve participant and recording identifiers through processing.
6. Report recording counts, packet counts, label counts, missing values, malformed vectors, duplicate recordings, and participant distribution.
7. Save only derived metadata or caches outside raw dataset directories.

**Expected inputs:**  
928 raw CSV files under `WiFall/`, with `ID0`-`ID9` participant folders.

**Expected outputs:**  
Reusable loader API, dataset inventory, schema report, and loader unit tests.

**Tools or libraries:**  
Python, csv or Pandas, NumPy, ast or safe numeric parsing, pytest or unittest.

**Validation and testing criteria:**
- Exactly 928 recording files are discovered.
- Every discovered recording loads 184 or more packets and a 104-element vector in every packet.
- No missing or malformed CSI values remain in usable recordings.
- Folder label and `taget` agree for all recordings.
- Participant and recording IDs are unique and retained.
- A test proves that raw CSV files are not modified.

**Conditions before moving to the next phase:**
- Loader passes tests on all 928 recordings.
- The CSI representation decision is recorded in code comments or report text.
- Data-loading issues are either resolved or explicitly logged.

**Actual Phase 2 progress:**
- Added reusable discovery, parsing, recording-load, and report-generation code in `src/wifall_svm/dataset.py`.
- Exported the loader API through `src/wifall_svm/__init__.py`.
- Added `scripts/inspect_dataset.py` for reproducible report generation.
- Added synthetic loader, parser, mismatch, and CSI-length tests in `tests/test_dataset.py`.
- Generated machine-readable and readable reports at `outputs/dataset_inspection.json` and `outputs/dataset_inspection.md`.
- Inspected 928 CSV recordings and 232,941 packet rows across ID0-ID9 and five activity folders.
- Recording counts: ID0 32, ID1 32, ID2 640, ID3 32, ID4 32, ID5 32, ID6 32, ID7 32, ID8 32, and ID9 32.
- Activity recording counts: Jump 116, fall 464, sit 116, stand 114, and walk 118.
- Binary recording counts: fall 464 and non-fall 464.
- Binary packet counts: fall 116,636 and non-fall 116,305.
- All 232,941 packet CSI vectors contain exactly 104 values.
- Missing, malformed, non-numeric, non-string, and infinite CSI counts are all zero.
- The `taget` column exists in every recording and has zero missing values.
- Folder activity names match `taget` in all recordings; mismatched recordings equal zero.
- `ID2` contributes 640 of 928 recordings and is markedly overrepresented.
- The CSV provides no documented evidence that the 104 values are I/Q pairs, amplitude, or phase; this interpretation remains unresolved.
- Raw file checksums were captured before and after Phase 2 and remained unchanged.
- `python -m pytest`: 7 tests passed.
- Reproducible full inspection command: `PYTHONPATH=src .venv/bin/python scripts/inspect_dataset.py`
- No preprocessing, windowing, feature extraction, scaling, splitting, training, tuning, or evaluation was implemented.

## Phase 3 - Label Preparation and Split Design

**Status:** `DONE`

**Objective:**  
Create binary fall/non-fall labels and a leakage-safe evaluation plan that respects participant and recording boundaries.

**Why this phase is necessary:**  
Random packet-level splitting would mix packets from the same fall or non-fall recording and participants across training and testing. It would overstate results and weaken the academic conclusion.

**Tasks:**
1. Map `fall` to positive class `1` and `Jump`, `walk`, `stand`, and `sit` to negative class `0`.
2. Confirm label balance at file and packet levels.
3. Define a participant-held-out test strategy for independent participant generalization.
4. Implement a recording-aware GroupKFold or Leave-One-Participant-Out validation plan.
5. Keep every packet/window from one recording entirely inside one fold.
6. Document whether `ID2` is retained in training and how it is balanced.
7. Create a holdout participant set only after the final validation protocol is fixed.

**Expected inputs:**  
Validated loader output, participant IDs, recording IDs, activity labels.

**Expected outputs:**  
Binary label column or array, split indices, fold manifest, and label/split validation report.

**Tools or libraries:**  
Scikit-learn `GroupKFold` or `LeaveOneGroupOut`, Pandas, NumPy.

**Validation and testing criteria:**
- No recording or participant overlaps between train and test partitions.
- Each binary fold contains fall and non-fall recordings where required.
- The positive and negative class counts are reported before and after splitting.
- Fold assignments are deterministic.
- A test detects cross-participant or cross-recording leakage.

**Conditions before moving to the next phase:**
- The split protocol is finalized and documented.
- Fold inventory proves no leakage.
- A final test decision is reserved for held-out evaluation only.

**Actual Phase 3 progress:**
- Added reusable binary label and recording-index code in `src/wifall_svm/splits.py`.
- Added `scripts/design_splits.py` for reproducible label and participant-aware split reports.
- Added synthetic label, participant-table, mismatch, and leakage tests in `tests/test_splits.py`.
- Generated `outputs/split_design.json` and `outputs/split_design.md`.
- Validated 928 recordings and 232,941 packet rows with no folder/`taget` mismatches.
- Confirmed every participant contains 16 fall and 16 non-fall recordings, except ID2 contains 320 of each.
- Binary distributions are 464/464 recordings and 116,636/116,305 packet rows.
- Compared LOPO (10 folds), shuffled GroupKFold (5 folds), and shuffled StratifiedGroupKFold (5 folds).
- Automated leakage checks found zero recording overlaps, participant overlaps, or duplicate test recordings.
- Recommended LOPO as the primary participant-held-out protocol.
- Recorded ID2 as a major limitation: 640 of 928 recordings, 20 times the 32 recordings for each other participant.
- Reproducible command: `.venv/bin/python -m scripts.design_splits`
- `python -m pytest`: 11 tests passed.
- Raw dataset checksum remained unchanged.
- No preprocessing, windows, features, scaling, model training, tuning, or evaluation was implemented.

## Phase 4 - CSI Preprocessing and Windowing

**Status:** `DONE`

**Objective:**  
Clean the CSI series, determine the correct subcarrier representation, and segment recordings into valid fixed-size windows only if appropriate.

**Why this phase is necessary:**  
Raw packet vectors differ slightly in timing and may contain noise or the wrong complex representation. Fixed windows can provide repeated temporal samples, but only with recording-level and participant-level grouping preserved.

**Tasks:**
1. Inspect timestamp regularity, sequence continuity, RSSI, and CSI outliers.
2. Preserve or remove invalid packets according to evidence, especially invalid packet flags and missing or malformed CSI.
3. Convert flat 104-element CSI values into documented CSI features; if pairs are I/Q, derive amplitude and phase consistently.
4. Handle amplitude or phase safely, including phase unwrapping and duplicate or missing subcarriers.
5. Evaluate a packet-only baseline first and then fixed sliding windows if justified by evidence.
6. If windowing is added, decide and document window length, stride, and padding or dropping at recording boundaries.
7. Ensure window labels come only from the recording label and retain recording IDs.
8. Avoid filtering, smoothing, or feature statistics computed across train/test recordings.

**Expected inputs:**  
Validated recordings, split assignments, CSI representation decision.

**Expected outputs:**  
Preprocessing pipeline, cleaned packet representations, optional windowed series, preprocessing test report.

**Tools or libraries:**  
NumPy, Pandas, SciPy (optional), Scikit-learn preprocessing utilities.

**Validation and testing criteria:**
- Preprocessing is deterministic and shape-safe for all recordings.
- No future or test-recording statistics are used.
- Window boundaries do not cross recordings.
- Window/packet counts and class distributions are reported.
- Tests include short and long recordings.
- Preprocessing causes no leaked participant or recording metadata.

**Conditions before moving to the next phase:**
- Preprocessing behavior is fixed and tested.
- The packet-only versus windowed approach is selected with evidence.
- Remaining questions are resolved or documented as experimental variants.

**Actual Phase 4 progress:**
- Added reusable raw CSI validation and windowing code in `src/wifall_svm/preprocessing.py`.
- Exported the preprocessing API through `src/wifall_svm/__init__.py`.
- Added `scripts/analyze_preprocessing.py` for reproducible packet, timestamp, metadata, and CSI diagnostics.
- Added synthetic matrix-validation, window-boundary, identity, and raw-loading tests in `tests/test_preprocessing.py`.
- Generated `outputs/preprocessing_analysis.json` and `outputs/preprocessing_analysis.md`.
- Recording packet counts range from 184 to 285, with a median of 252.
- Median timestamp gap is 12 ms; 95th and 99th percentile gaps are 22 ms and 31 ms.
- Timestamp parse failures and negative timestamp gaps are zero.
- Sequence differences are normally 1: 232,013 ordinary increments.
- RSSI ranges from -84 to -25 dBm, with a median of -29 dBm.
- Noise floor ranges from -99 to -97 dBm.
- Invalid `first_word_invalid` packets equal zero.
- CSI values range from -44 to 42, with mean -0.497 and standard deviation 11.109.
- No CSI representation documentation identifies the 104 values as I/Q, amplitude, phase, or another representation.
- No missing, malformed, non-numeric, or infinite CSI values were found.
- No filtering, normalization, clipping, imputation, I/Q conversion, or amplitude/phase conversion was applied.
- Implemented a configurable prototype of 50-packet windows with a 25-packet stride; it creates 7,940 windows and drops partial tails.
- Minimum and maximum window counts are 6 and 10 per recording.
- Every prototype window retains participant ID, recording ID, activity, source path, and packet boundaries.
- Recommendation: establish a packet-level raw-CSI baseline first; consider 50-packet windows only as a supplementary representation later.
- `python -m pytest`: 16 tests passed.
- Raw dataset checksum remained unchanged.

## Phase 5 - Feature Extraction and Feature Scaling

**Status:** `DONE`

**Objective:**  
Build reproducible features from each CSI packet or temporal window and prepare them for SVM.

**Why this phase is necessary:**  
SVM is sensitive to feature scale. A compact feature set may be more interpretable and less susceptible to overfitting than exposing a 104-subcarrier signal directly.

**Tasks:**
1. Establish a simple packet feature baseline using CSI amplitude and/or statistical summaries.
2. For each packet or window, extract only defensible features such as mean, variance, standard deviation, RMS, range, skew, kurtosis, percentile summaries, subcarrier energy, temporal mean/variance, and slope or difference statistics.
3. Implement a leakage-free dimensionality or feature-selection policy; do not fit feature selection on the full dataset.
4. Fit `StandardScaler` inside each training fold only.
5. Optionally compare raw flattened 104-valued subcarrier features against compact statistical features.
6. Record feature names and descriptions for interpretability and the report.

**Expected inputs:**  
Cleaned packets or windows, recording/participant IDs, binary labels.

**Expected outputs:**  
Feature matrix, feature names, fitted fold preprocessing objects, feature summary, and feature extraction tests.

**Tools or libraries:**  
NumPy, Pandas, SciPy, Scikit-learn `StandardScaler`, Pipeline and feature-selection utilities.

**Validation and testing criteria:**
- Feature shapes match labels and IDs exactly.
- No infinite or NaN feature values are produced.
- Scalers and optional selectors are fitted only on training folds.
- Feature extraction is deterministic.
- The same pipeline can process a held-out recording.

**Conditions before moving to the next phase:**
- One baseline feature representation is fixed.
- Scaling is implemented without leakage.
- Feature and sample units are documented.

**Actual Phase 5 progress:**
- Added reusable packet, window, feature-quality, and scaling code in `src/wifall_svm/features.py`.
- Exported feature and scaler APIs through `src/wifall_svm/__init__.py`.
- Added `scripts/analyze_features.py` for reproducible representation analysis.
- Added synthetic raw, statistical, window, quality, and held-out scaler tests in `tests/test_features.py`.
- Generated `outputs/feature_analysis.json` and `outputs/feature_analysis.md`.
- Raw flattened representation: 104 values per packet, preserving all source positions.
- Packet statistical representation: 16 features per packet.
- Window statistical representation: 22 features per 50-packet window.
- Packet feature matrix shape: 232,941 rows by 16 columns.
- Window feature matrix shape: 7,940 rows by 22 columns.
- Packet and window matrices contain no NaN, infinite, constant, or duplicate-name features.
- Raw 104-value vectors remain unchanged; no I/Q, amplitude, or phase interpretation is assumed.
- Timestamp features were not created because gaps are irregular; sequence number was not treated as a clock.
- Implemented `Pipeline([("scaler", StandardScaler())])` fit/transform helpers that preserve train-only fitting.
- Synthetic testing verifies that transforming held-out data does not change fitted training means or scales.
- Recommendation: compare raw packet and packet-statistical representations in Phase 6 using identical LOPO folds; retain window statistics as a supplementary option.
- `python -m pytest`: 23 tests passed.
- Raw dataset checksum remained unchanged.

## Phase 6 - SVM Implementation, Training, and Parameter Selection

**Status:** `DONE`

**Objective:**  
Implement and tune a linear baseline and an RBF SVM using a participant-aware cross-validation protocol.

**Why this phase is necessary:**  
The project requirement is an individual SVM implementation. Tuning must be performed independently inside folds so held-out generalization remains meaningful.

**Tasks:**
1. Implement a Scikit-learn `SVC` linear baseline with class weighting considered.
2. Implement an RBF `SVC` candidate.
3. Add scaling and feature extraction inside a single reproducible pipeline.
4. Tune regularization `C` and RBF `gamma` using participant-aware training folds.
5. Use grid or randomized search only over training data.
6. Compare linear and RBF results using equal folds and the same feature representation.
7. Set random seeds and keep all model artifacts and parameter values.
8. Use `class_weight='balanced'` if participant-aware fold counts justify it, and report the choice.

**Expected inputs:**  
Fold assignments, scaled feature matrices, binary labels, selected feature representation.

**Expected outputs:**  
Trained candidate models, selected hyperparameters, cross-validation results, model and pipeline artifacts.

**Tools or libraries:**  
Scikit-learn `SVC`, `Pipeline`, `GridSearchCV` or equivalent, NumPy, Pandas, joblib or pickle.

**Validation and testing criteria:**
- Cross-validation uses recording/participant groups rather than individual rows.
- All candidate kernels use identical fold assignments.
- Hyperparameters are selected only from training portions.
- No hyperparameter choice is based on final holdout results.
- The pipeline reproduces the same predictions under the fixed environment and seed.

**Conditions before moving to the next phase:**
- Linear and RBF candidates are compared by participant-aware validation.
- Final model selection rationale is documented.
- No test/holdout data has informed model selection.

**Actual Phase 6 progress:**
- Added reusable LOPO, feature-matrix, LinearSVC, Nyström-RBF, inner-tuning, and artifact code in `src/wifall_svm/svm_training.py`.
- Added `scripts/train_svm_phase6.py` for reproducible Phase 6 training.
- Added synthetic LinearSVC, Nyström pipeline, and LOPO recording-leakage tests in `tests/test_svm_training.py`.
- Raw float32 packet matrix: 232,941 x 104 (96,903,456 bytes).
- Statistical float32 packet matrix: 232,941 x 16 (14,908,224 bytes).
- Exact RBF `SVC` was not launched because its kernel-space/solver cost was excessive for the full packet dataset.
- Implemented LinearSVC on raw CSI and LinearSVC on statistical CSI.
- Implemented Nyström-approximate RBF with 100 components plus LinearSVC on statistical CSI.
- Used 10-fold LOPO outer training and participant GroupKFold inner tuning with balanced-accuracy scoring.
- Inner tuning used at most 32 evenly spaced packets per recording and 4096 packets per participant.
- Completed 30 model-fold jobs across all 10 outer LOPO folds with zero failures.
- Saved 30 outer-fold pipeline artifacts under `outputs/phase6/full/models/`.
- Full report: `outputs/phase6/full/svm_training.md` and `outputs/phase6/full/svm_training.json`.
- Inner results varied across folds and are not presented as final independent evaluation.
- Raw dataset checksum remained unchanged.
- `python -m pytest`: 26 tests passed before final report update.

## Phase 7 - Independent Evaluation

**Status:** `DONE`

**Objective:**  
Evaluate the selected SVM on a final independent test split and using participant-aware sensitivity analyses.

**Why this phase is necessary:**  
The academic requirement is evidence of testing and evaluation. Results must include overall performance and error patterns, not only a headline accuracy score.

**Tasks:**
1. Train the selected pipeline only on the final training partition and evaluate it once on the independent holdout.
2. Report accuracy, precision, recall, F1, specificity, confusion matrix, balanced accuracy, and ROC-AUC if probability or decision scores are used consistently.
3. Report positive-class recall and false-negative count for fall detection explicitly.
4. Compare recording-level aggregation with row/window-level metrics if windowing is used.
5. Run leave-one-participant-out or participant fold reporting to assess generalization.
6. Compare against simple baselines and the linear SVM candidate.
7. Produce bootstrap confidence intervals or equivalent uncertainty estimates only if sample independence assumptions are stated.

**Expected inputs:**  
Final fixed train/test split, selected SVM pipeline, participant and recording IDs.

**Expected outputs:**  
Metrics JSON or CSV, confusion matrices, participant-fold table, ROC or PR data, predictions, and evaluation log.

**Tools or libraries:**  
Scikit-learn metrics, NumPy, Pandas, Matplotlib, SciPy or bootstrapping utilities.

**Validation and testing criteria:**
- Final holdout is not reused for tuning or feature selection.
- Metrics are calculated at the declared sample unit and the unit is explained.
- No participant appears in both sides of the final split.
- Confusion matrix totals match prediction counts.
- Fall false negatives are separately visible and reproducible.

**Conditions before moving to the next phase:**
- Final metrics and holdout methodology are documented.
- Uncertainty, per-participant variation, and class imbalance issues are reported.
- The result artifacts needed for figures and the report exist.

**Actual Phase 7 progress:**
- Added metric, macro-average, and recording-aggregation code in `src/wifall_svm/evaluation.py`.
- Added `scripts/evaluate_models.py` to load saved Phase 6 artifacts and evaluate corresponding held-out LOPO participants.
- Added correctness tests in `tests/test_evaluation.py`.
- Generated [evaluation_report.md](/home/nasir/Desktop/WiFi-Fall-Detection-SVM/outputs/phase7/evaluation_report.md) and [evaluation_results.json](/home/nasir/Desktop/WiFi-Fall-Detection-SVM/outputs/phase7/evaluation_results.json).
- Saved packet and recording predictions for all three models under `outputs/phase7/predictions/`.
- Generated packet and recording confusion matrices under `outputs/phase7/figures/`.
- Packet predictions cover 232,941 rows across all 10 participants and 928 recordings.
- Recording predictions cover 928 recording majority-vote outcomes per model.
- Linear raw packet pooled result: accuracy 0.503063, balanced accuracy 0.503061, precision 0.503763, recall 0.504484, specificity 0.501638, F1 0.504123, ROC-AUC 0.504012, false negatives 57,795.
- Linear raw participant macro balanced accuracy: 0.501906.
- Linear raw recording pooled result: balanced accuracy 0.529095, recall 0.521552, false negatives 222.
- Statistical LinearSVC packet pooled result: accuracy 0.571977, balanced accuracy 0.571889, precision 0.564647, recall 0.633981, specificity 0.509798, F1 0.597308, ROC-AUC 0.585284, false negatives 42,691.
- Statistical LinearSVC participant macro balanced accuracy: 0.517265.
- Statistical LinearSVC recording pooled result: balanced accuracy 0.711207, recall 0.795259, false negatives 95.
- Nyström approximate RBF packet pooled result: accuracy 0.622750, balanced accuracy 0.622726, precision 0.619412, recall 0.639502, specificity 0.605950, F1 0.629297, ROC-AUC 0.630728, false negatives 42,047.
- Nyström approximate RBF participant macro balanced accuracy: 0.533450.
- Nyström approximate RBF recording pooled result: balanced accuracy 0.795259, recall 0.840517, false negatives 74.
- Recording aggregation used untrained majority voting over packet predicted labels.
- Evaluation runtime: 171.670 seconds.
- `python -m pytest`: 30 tests passed.
- No model retraining or retuning code appears in the evaluation implementation.
- Raw dataset checksum remained unchanged.

## Phase 8 - Result Visualization and Error Analysis

**Status:** `DONE`

**Objective:**  
Present model performance and diagnose where the SVM succeeds or fails.

**Why this phase is necessary:**  
Visual evidence supports the report and presentation and reveals overfitting, class bias, participant sensitivity, or preprocessing defects.

**Tasks:**
1. Plot confusion matrices for row/window and recording-level units.
2. Plot ROC and precision-recall curves using recorded or calibrated score data.
3. Plot participant fold and kernel comparisons.
4. Plot feature distributions and training versus test score distributions.
5. Inspect false negatives and false positives by participant and activity.
6. Plot learning or hyperparameter diagnostics if useful.
7. Export publication-quality figures with clear titles, labels, legends, and captions.

**Expected inputs:**  
Saved predictions and metrics, participant map, activity labels.

**Expected outputs:**  
Versioned PNG or PDF figures, concise analysis tables, and an error-analysis section.

**Tools or libraries:**  
Matplotlib, Pandas, NumPy.

**Validation and testing criteria:**
- Every figure is generated from saved project results rather than manually entered values.
- Axes, units, and sample definitions are clear.
- Figure totals and metrics match evaluation output.
- No misleading truncated scale or omitted class context.

**Conditions before moving to the next phase:**
- Required plots exist and are traceable to result artifacts.
- Error analysis identifies limitations and no unsupported claims are made.

**Actual Phase 8 progress:**
- Added derived-visualization code in `scripts/visualize_results.py`.
- Added Phase 7 prediction error analysis in `scripts/analyze_errors.py`.
- Added metric and visualization consistency tests in `tests/test_visualization.py`.
- Generated `outputs/phase8/visualization_analysis.md` and `outputs/phase8/visualization_analysis.json`.
- Generated 10 model, participant, false-negative, and ROC/PR figures in `outputs/phase8/figures/`.
- Generated per-model packet and recording error tables plus false-negative/false-positive recording CSV files.
- Linear raw packet/recording false negatives: 57,795 and 222.
- Statistical LinearSVC packet/recording false negatives: 42,691 and 95.
- Approximate RBF packet/recording false negatives: 42,047 and 74.
- Approximate RBF recording majority voting produced the strongest existing recording pooled accuracy (0.795259) and recall (0.840517).
- Majority-voting accuracy changes versus packet accuracy were +0.026032, +0.139229, and +0.172509 for raw linear, statistical linear, and approximate RBF respectively.
- ID2 is the largest packet-error contributor for every model because of its 640-recording contribution.
- Pooled and participant macro metrics were independently recomputed and verified.
- Recording false-negative activities were all `fall`; false-positive activities varied by model and included Jump, sit, stand, and walk.
- No new threshold, retraining, retuning, or Phase 7 prediction modification was performed.
- `python -m pytest`: 33 tests passed.
- Raw dataset checksum remained unchanged.

## Phase 9 - Documentation and Individual Report

**Status:** `DONE`

**Objective:**  
Prepare an individual academic report covering the problem, method, implementation, evaluation, results, limitations, and responsible contribution.

**Why this phase is necessary:**  
The university brief requires an individual report and source code. The report must demonstrate independent understanding rather than restating FYP implementation history.

**Tasks:**
1. Describe the FYP domain and define the semester project's narrower binary fall-detection problem.
2. Explain the dataset and verify every stated count against generated evidence.
3. Explain CSI representation, preprocessing, feature extraction, split design, SVM kernels, and tuning.
4. Present methodology and repeatable setup.
5. Include final cross-validation and independent test results.
6. Include individual implementation and analysis statements, limitations, and future work.
7. Cite the official course brief and dataset/source information available to the project.
8. Include source-code location and instructions for reproducing results.
9. Clearly distinguish implementation decisions made by this project from any existing FYP work.

**Expected inputs:**  
Approved scope, source code, metrics, figures, environment manifest, roadmap status.

**Expected outputs:**  
Final report source and rendered PDF or DOCX; README; source-code package.

**Tools or libraries:**  
LaTeX or Word/LibreOffice, citation manager if needed, project scripts and figures.

**Validation and testing criteria:**
- Every reported result is traceable to a saved artifact.
- Dataset counts, model parameters, split counts, and metrics are internally consistent.
- No fake or undocumented results are included.
- Reproduction instructions work from a clean environment.
- Sources and the individual contribution are clearly identified.

**Conditions before moving to the next phase:**
- Report accurately reflects implementation and evidence.
- No missing requirement or obvious contradictory result remains.
- Source code and report pass final reproducibility checks.

**Actual Phase 9 progress:**
- Created the complete editable Markdown report at `report/semester_project_report.md`.
- Created the factual/citation gap register at `report/factual_citation_gaps.md`.
- Added `scripts/audit_report.py` and `tests/test_report.py` for evidence and deliverable auditing.
- The report includes title, abstract, introduction, objectives, background, dataset, methodology, implementation, experimental setup, results, discussion, limitations, conclusion, references, and appendices.
- Verified public metadata for the related WiFall conference and journal publications and the SVM reference.
- Marked the exact CSV dataset provenance/license and 104 CSI physical representation as unresolved manual gaps.
- Cross-check audit passed for 928 recordings, 232,941 packets, packet confusion totals, participant coverage, and 10 Phase 8 figures.
- Corrected reporting of participant macro and recording-level precision and F1 values against `evaluation_results.json`.
- Reported exact RBF feasibility limitations and the Nyström approximation limitation without claiming exact RBF evidence.
- Preserved distinction among Phase 6 inner tuning, Phase 7 independent LOPO evaluation, and Phase 8 visualization.
- Raw dataset checksum remained unchanged.

## Phase 10 - Presentation and Submission Preparation

**Status:** `DONE`

**Objective:**  
Create and rehearse a concise individual presentation and assemble the complete submission package.

**Why this phase is necessary:**  
The official requirements ask for an individual presentation and complete source-code, results, and report deliverables.

**Tasks:**
1. Create slides covering objective, dataset, binary labels, preprocessing, SVM theory, validation, results, and limitations.
2. Use only verified figures and tables.
3. Explain the participant-held-out and fold strategy to show academic independence.
4. Prepare a short live demonstration or reproducible command walkthrough.
5. Rehearse timing and prepare answers about class imbalance, CSI interpretation, hyperparameters, leakage, and fall false negatives.
6. Package source code, environment manifest, README, report, slides, and result artifacts.
7. Exclude raw dataset files unless submission rules or supervisor guidance explicitly require them.

**Expected inputs:**  
Final report, verified figures, source code, metrics, environment setup.

**Expected outputs:**  
Presentation slides, rehearsal notes, submission ZIP or directory, reproducibility checklist.

**Tools or libraries:**  
LibreOffice Impress or Beamer/Slides, PDF tools, packaging utilities.

**Validation and testing criteria:**
- Presentation matches the report and measured results.
- A clean run reproduces the demonstrated output.
- Submission contains all requested deliverables.
- Submission filenames and directory structure are clear.
- No secrets, unrelated data, or modified raw recordings are included.

**Conditions before moving to the next phase:**
- The project is ready for submission.
- Final artifacts are verified and report status is recorded as `DONE`.
- Blocked or unresolved items are explicitly listed rather than hidden.

**Actual Phase 10 progress:**
- Added `python-pptx==1.0.2` to the environment manifest.
- Generated `presentation.pptx` with 19 slides and a 16:9 layout.
- Presentation opens and can be read with python-pptx.
- Added verified data tables and existing Phase 8/Phase 7 figures.
- Created `presentation_guide.md` with slide-by-slide speaking points and likely Q&A.
- Created `submission_checklist.md` with deliverables, reproduction commands, integrity checks, and manual blockers.
- Added `tests/test_presentation.py` for presentation existence, slide count, text, and support-document checks.
- Complete test suite: 38 tests passed.
- Raw dataset checksum remained unchanged.
- Removed temporary PowerPoint lock artifact.
- No additional project phases were created.

## Implementation Decisions That Need Approval

The following decisions can be resolved during their named phases but must not be silently assumed:

1. The exact unit of classification: packet versus fixed window.
2. The meaning of the 104 CSI values and whether to derive I/Q, amplitude, phase, or direct flattened features.
3. A fixed held-out participant strategy, or Leave-One-Participant-Out, for final independent validation.
4. Whether windowed features are necessary after establishing a packet baseline.
5. Whether to use amplitude-only, amplitude plus phase, or compact statistical features.
6. Whether linear SVM or RBF SVM is selected, and the tuning search ranges.
7. Whether class weighting is needed despite the near-balanced binary file and packet counts.
8. The required report format and presentation format, if the university provides one outside this brief.

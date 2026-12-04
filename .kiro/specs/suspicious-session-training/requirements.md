# Requirements Document

## Implementation decisions

The actual CSV schema is authoritative: 28 parsed features + 12 numeric features + 10 fixed one-hot features = 50 baseline features, plus retained noise columns. Feature count/exclusions must be derived from the fitted pipeline. Noise selection is confined to each outer training partition; the final selection is recomputed on all labelled data. PR-AUC is average precision. Data defaults to the repository root. Reproducibility covers metrics/predictions in the same pinned environment; timestamps/timings and cross-platform binary identity are not guaranteed. Part 2 streaming is outside this training specification.

## Introduction

This document specifies the requirements for Part 1 of the ML Engineer Intern take-home assignment: building a production-ready training pipeline for a binary classifier that identifies suspicious user sessions. The focus is on reproducible training with excellent feature engineering, not on achieving the highest model accuracy. The trained model artifact will be consumed by a streaming pipeline (Part 2).

## Glossary

- **Training_Pipeline**: The complete scikit-learn Pipeline object that includes feature transforms and the trained classifier
- **Model_Artifact**: The serialized Training_Pipeline saved to disk using joblib
- **Raw_Column**: One of the four columns requiring feature engineering (event_ts, sensor_payload, granted_permissions, client_ua)
- **Feature_Parser**: A pure function that transforms a Raw_Column value into numeric or categorical features, tolerant to malformed input
- **Training_Data**: The sessions_train.csv file containing 15,368 labeled sessions (~4.2% positive class)
- **Account_ID**: The account identifier used to group sessions for cross-validation without data leakage
- **Suspicious_Session**: A session labeled with 1, indicating confirmed suspicious behavior
- **Normal_Session**: A session labeled with 0, indicating confirmed normal behavior
- **Class_Imbalance**: The asymmetry in label distribution (~4.2% positive, ~95.8% negative)
- **Reproducibility**: The ability to recreate identical training results on different machines and runs

## Requirements

### Requirement 1: Feature Engineering for Raw Columns

**User Story:** As an ML engineer, I want to transform all four raw columns into meaningful features, so that the model can learn from information that would otherwise be inaccessible.

#### Acceptance Criteria

1. WHEN the Training_Pipeline receives an event_ts column, THE Event_Timestamp_Parser SHALL extract at least two time-based features (such as hour of day, day of week, or time since epoch)
2. WHEN the Training_Pipeline receives a sensor_payload column, THE Sensor_JSON_Parser SHALL parse the JSON structure and extract numeric features from the sensor statistics
3. WHEN the Training_Pipeline receives a granted_permissions column, THE Permission_Parser SHALL transform the semicolon-separated list into countable or categorical features
4. WHEN the Training_Pipeline receives a client_ua column, THE User_Agent_Parser SHALL normalize the inconsistent formats and extract structured information
5. THE Training_Pipeline SHALL NOT drop any of the four Raw_Columns without feature extraction
6. THE Training_Pipeline SHALL NOT pass any of the four Raw_Columns directly to the model without transformation

### Requirement 2: Robust Parsing with Error Tolerance

**User Story:** As an ML engineer, I want parsers that gracefully handle malformed input, so that the trained pipeline can score malformed records in production without crashing.

#### Acceptance Criteria

1. WHEN a Feature_Parser encounters unparseable JSON in sensor_payload, THE Feature_Parser SHALL return NaN or zero values for the extracted features
2. WHEN a Feature_Parser encounters an invalid timestamp in event_ts, THE Feature_Parser SHALL return NaN or a default value
3. WHEN a Feature_Parser encounters unexpected text in numeric fields, THE Feature_Parser SHALL return NaN without raising an exception
4. WHEN a Feature_Parser encounters missing or null input, THE Feature_Parser SHALL return NaN or a default value
5. THE Feature_Parser SHALL NOT raise exceptions during parsing that would halt the training or scoring process

### Requirement 3: Parser Implementation as Importable Functions

**User Story:** As an ML engineer, I want feature engineering code in importable Python modules, so that the same code can be used in both training and streaming without duplication.

#### Acceptance Criteria

1. THE Feature_Parser functions SHALL be defined in src/<package>/features.py or equivalent module files
2. THE Feature_Parser functions SHALL NOT be defined in Jupyter notebooks
3. THE Training_Pipeline SHALL import Feature_Parser functions from the feature module
4. THE Feature_Parser functions SHALL be pure functions or transformer classes compatible with scikit-learn Pipeline
5. THE Feature_Parser functions SHALL include type hints and docstrings

### Requirement 4: Single Scikit-Learn Pipeline Architecture

**User Story:** As an ML engineer, I want a single Pipeline object containing all transforms and the model, so that training and serving use identical feature engineering logic.

#### Acceptance Criteria

1. THE Training_Pipeline SHALL be a single scikit-learn Pipeline or ColumnTransformer + Pipeline object
2. THE Training_Pipeline SHALL include all feature transformations (parsing, scaling, encoding) as Pipeline steps
3. THE Training_Pipeline SHALL include the trained classifier as the final Pipeline step
4. WHEN the Training_Pipeline is fitted, THE Training_Pipeline SHALL transform raw inputs and train the model in one .fit() call
5. WHEN the Model_Artifact is loaded, THE Model_Artifact SHALL apply feature engineering and prediction through .predict() or .predict_proba() without additional preprocessing code

### Requirement 5: Account-Grouped Cross-Validation

**User Story:** As an ML engineer, I want to evaluate the model using account-grouped cross-validation, so that evaluation accurately reflects performance on unseen accounts.

#### Acceptance Criteria

1. WHEN performing cross-validation, THE Training_Pipeline SHALL use GroupKFold or GroupShuffleSplit with Account_ID as the grouping key
2. THE Training_Pipeline SHALL NOT split training and validation sets randomly by session
3. WHEN calculating evaluation metrics, THE Training_Pipeline SHALL ensure that all sessions from one Account_ID appear in only one fold
4. THE Training_Pipeline SHALL log or save evaluation metrics from cross-validation

### Requirement 6: Class Imbalance Handling

**User Story:** As an ML engineer, I want to explicitly address the 4.2% positive class imbalance, so that the model learns to detect suspicious sessions rather than predicting all sessions as normal.

#### Acceptance Criteria

1. THE Training_Pipeline SHALL use class_weight='balanced' or equivalent weighting in the classifier
2. THE Training_Pipeline SHALL evaluate model performance using metrics appropriate for imbalanced data (precision, recall, F1, PR-AUC, or ROC-AUC)
3. THE Training_Pipeline SHALL NOT rely solely on accuracy as the evaluation metric
4. THE Training_Pipeline SHALL log or save the chosen evaluation metrics to a file or console

### Requirement 7: Missing Value Handling

**User Story:** As an ML engineer, I want to handle missing values in sensor_consistency and battery_level, so that the model can train on all available data.

#### Acceptance Criteria

1. WHEN the Training_Pipeline encounters missing values in sensor_consistency or battery_level, THE Training_Pipeline SHALL apply imputation or handle missingness explicitly
2. THE Training_Pipeline SHALL NOT drop rows solely because of missing values in sensor_consistency or battery_level
3. THE Missing Value Handler SHALL be part of the Training_Pipeline to ensure consistency between training and serving

### Requirement 8: Reproducible Training with Pinned Random Seeds

**User Story:** As an ML engineer, I want reproducible training results, so that re-running the training produces identical model weights and metrics.

#### Acceptance Criteria

1. WHEN training the model, THE Training_Pipeline SHALL set random_state or seed parameters for all stochastic operations
2. THE Training_Pipeline SHALL set a global random seed (numpy.random.seed) at the start of training
3. WHEN the training script is run twice with the same data and configuration, THE Training_Pipeline SHALL produce identical Model_Artifact files
4. THE Training_Pipeline SHALL document the random seed value in code or configuration

### Requirement 9: Simple Baseline Model

**User Story:** As an ML engineer, I want to use a simple, interpretable baseline model, so that I can focus on feature engineering and pipeline quality rather than hyperparameter tuning.

#### Acceptance Criteria

1. THE Training_Pipeline SHALL use LogisticRegression, DecisionTreeClassifier, or RandomForestClassifier as the classifier
2. THE Training_Pipeline SHALL NOT use deep learning models, gradient boosting with extensive tuning, or ensemble stacking
3. THE Training_Pipeline SHALL NOT perform hyperparameter tuning via GridSearchCV or RandomizedSearchCV unless it completes in under 2 minutes
4. THE Training_Pipeline SHALL prioritize code clarity and reproducibility over marginal accuracy gains

### Requirement 10: Model Artifact Serialization and Versioning

**User Story:** As an ML engineer, I want to serialize the trained pipeline and commit it to the repository, so that the streaming pipeline can load and use it without retraining.

#### Acceptance Criteria

1. WHEN training completes, THE Training_Pipeline SHALL serialize the fitted Pipeline object using joblib.dump()
2. THE Model_Artifact SHALL be saved to the models/ directory with a descriptive filename
3. THE Model_Artifact file SHALL be committed to the Git repository
4. THE Training_Pipeline SHALL save a metadata file (JSON or text) alongside the Model_Artifact containing training date, Python version, library versions, and evaluation metrics
5. THE Model_Artifact file size SHALL be under 100 MB to allow Git commit without LFS

### Requirement 11: Makefile Target for Training

**User Story:** As a user, I want to run `make train` to execute the entire training pipeline, so that I can reproduce the model from a fresh checkout.

#### Acceptance Criteria

1. WHEN a user runs `make train` from the project root, THE Makefile SHALL execute the training script
2. THE `make train` target SHALL invoke the virtual environment Python interpreter directly
3. WHEN training completes successfully, THE `make train` target SHALL write the Model_Artifact to models/ and log a success message
4. WHEN training fails, THE `make train` target SHALL exit with a non-zero status code and display the error message
5. THE `make train` target SHALL complete in under 5 minutes on a typical laptop with the provided training data

### Requirement 12: Pinned Dependencies in requirements.txt

**User Story:** As a user, I want all Python dependencies pinned to exact versions, so that the training environment can be reproduced on any machine.

#### Acceptance Criteria

1. THE requirements.txt file SHALL list all Python dependencies with exact versions using `==` syntax
2. THE requirements.txt file SHALL include pandas, numpy, scikit-learn, and joblib with pinned versions
3. THE requirements.txt file SHALL NOT use version ranges (>=, ~=, *) or unpinned package names
4. WHEN a user runs `pip install -r requirements.txt`, THE installation SHALL reproduce the exact environment used for training

### Requirement 13: Environment Isolation with Virtual Environment

**User Story:** As a user, I want to create an isolated Python environment, so that dependencies do not conflict with system packages.

#### Acceptance Criteria

1. THE Makefile SHALL provide a `make install` target that creates a virtual environment in .venv/
2. THE `make install` target SHALL activate the virtual environment and install pinned dependencies from requirements.txt
3. THE `make install` target SHALL work on Windows, Linux, and macOS using `python -m venv`
4. THE project SHALL document the exact Python version required (e.g., Python 3.11) in the README

### Requirement 14: Relative Paths for Portability

**User Story:** As a user, I want all file paths to be relative to the project root, so that the code runs on any machine without path modifications.

#### Acceptance Criteria

1. THE training script SHALL use relative paths for data files (e.g., `data/sessions_train.csv` or `sessions_train.csv`)
2. THE training script SHALL use relative paths for output files (e.g., `models/pipeline.joblib`)
3. THE training script SHALL NOT contain hard-coded absolute paths like `/Users/name/...` or `C:\Users\...`
4. THE training script SHALL allow path configuration via environment variables with relative defaults

### Requirement 15: Training Output and Logging

**User Story:** As a user, I want informative logging during training, so that I can monitor progress and diagnose issues.

#### Acceptance Criteria

1. WHEN training starts, THE training script SHALL log the Python version, library versions, and data file paths
2. WHEN training is in progress, THE training script SHALL log each cross-validation fold completion
3. WHEN training completes, THE training script SHALL log evaluation metrics (precision, recall, F1, AUC)
4. WHEN training fails, THE training script SHALL log a descriptive error message with context
5. THE training script SHALL use the Python logging module instead of print statements

### Requirement 16: Parser Round-Trip Property Testing (Preparatory)

**User Story:** As an ML engineer, I want to identify which parsers should have round-trip tests, so that I can ensure serialization and deserialization correctness.

#### Acceptance Criteria

1. IF a Feature_Parser serializes or formats data back to its original representation, THEN THE Feature_Parser SHALL have a corresponding pretty-printer or formatter function
2. IF a pretty-printer function exists for a Feature_Parser, THEN THE project SHALL include a round-trip property test: parse(format(x)) should equal x for valid inputs
3. THE User_Agent_Parser SHALL be evaluated for round-trip testability (parsing and formatting client_ua strings)
4. THE Sensor_JSON_Parser SHALL be evaluated for round-trip testability (parsing and re-serializing JSON)

### Requirement 17: Noise Column Verification

**User Story:** As an ML engineer, I want to verify whether noise_a, noise_b, and noise_c contain signal, so that I can decide whether to include them as features.

#### Acceptance Criteria

1. THE training script or exploratory analysis SHALL compute the correlation or feature importance of noise_a, noise_b, and noise_c with the label
2. IF noise columns have near-zero importance or correlation, THEN THE Training_Pipeline SHALL exclude them from features
3. IF noise columns are excluded, THEN THE README SHALL document the decision and evidence
4. THE Training_Pipeline SHALL make the noise column inclusion/exclusion decision explicit in code or configuration

### Requirement 18: Documentation of Feature Engineering Decisions

**User Story:** As a reviewer, I want to read documentation explaining each feature engineering choice, so that I can evaluate the engineering judgment behind the solution.

#### Acceptance Criteria

1. THE README.md SHALL include a "Feature Engineering" section describing transformations applied to each Raw_Column
2. THE README.md SHALL explain the rationale for each feature extraction choice (e.g., "Extracted hour_of_day from event_ts to capture time-of-day patterns")
3. THE README.md SHALL document which features were tried and discarded, if any
4. THE README.md SHALL document how missing values and malformed inputs are handled

### Requirement 19: Evaluation Methodology Documentation

**User Story:** As a reviewer, I want to read documentation explaining the evaluation methodology, so that I can assess whether the reported metrics are trustworthy.

#### Acceptance Criteria

1. THE README.md SHALL include an "Evaluation" section describing the cross-validation strategy
2. THE README.md SHALL explain why account-grouped cross-validation was chosen
3. THE README.md SHALL report the evaluation metrics (precision, recall, F1, AUC) and interpret their meaning
4. THE README.md SHALL state what performance is expected on new, unseen accounts based on cross-validation results

### Requirement 20: Confidence and Limitations Documentation

**User Story:** As a reviewer, I want to read what the author is least confident about, so that I can focus my review on the riskiest areas.

#### Acceptance Criteria

1. THE README.md SHALL include a section stating what the author is least confident about in the training pipeline
2. THE README.md SHALL identify at least one potential weakness or limitation in the feature engineering or evaluation
3. THE README.md SHALL be honest about uncertainties rather than presenting all choices as optimal

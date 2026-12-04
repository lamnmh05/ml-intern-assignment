# Implementation Plan: Suspicious Session Training System (Part 1)

## Overview

Completed, including optional tasks. See [verification.md](verification.md) for measured results, clean-copy checks and implementation amendments. Historical Kiro execution metadata is preserved.

Implementation amendment: use the actual CSV schema: 28 parsed + 12 numeric + 10 one-hot features = 50 baseline features; add one for each retained noise column. Noise selection uses only the training partition of each outer GroupKFold split. PR-AUC means average precision; importance threshold is an absolute 0.01 AP decrease. Python 3.11, input directory defaults to project root. Local commits only; no push.

Convert the requirements and design into discrete, implementable coding tasks. This plan progresses from project setup through feature engineering, testing, and final artifact delivery. Each task is designed to be completed in 15-60 minutes and builds incrementally on previous work.

**Key Design Principles:**
- **Single Pipeline Architecture**: All feature transforms and model training use one scikit-learn Pipeline
- **Parser Robustness**: Feature parsers never raise exceptions; they return NaN or defaults on malformed input
- **Importable Code**: Feature parsers live in importable modules, not notebooks (ready for Part 2 streaming)
- **Property-Based Testing**: Core parsers validated with 100+ randomized inputs via Hypothesis
- **Reproducibility**: Pinned dependencies, relative paths, explicit random seeds

---

## Phase 1: Project Setup & Dependencies

- [x] 1. Set up project directory structure
  - Create directories: `src/training/`, `tests/`, `models/`, `output/`, `data/`
  - Create `src/__init__.py` and `src/training/__init__.py`
  - Create `.gitignore` with entries: `.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `output/`, `*.egg-info/`
  - _Requirements: 13.1, 14.1, 14.2_

- [x] 2. Create Makefile with core targets
  - Implement `make install` target: create `.venv/`, upgrade pip, install from requirements.txt
  - Implement `make train` target: activate venv and run `python -m src.training.train`
  - Implement `make test` target: activate venv and run `pytest tests/ -v --cov=src`
  - Implement `make clean` target: remove `output/*`, `__pycache__/`, `.pytest_cache/`, `.pyc` files (preserve models/)
  - Verify Makefile uses POSIX shell syntax (compatible with Windows, Linux, macOS)
  - _Requirements: 11.1, 11.2, 11.3, 11.4, 11.5_

- [x] 3. Create requirements.txt with pinned versions
  - Pin pandas==2.1.4, numpy==1.26.0, scikit-learn==1.3.2, joblib==1.3.2
  - Pin hypothesis==6.88.0, pytest==7.4.3, pytest-cov==4.1.0
  - Add any additional dependencies (e.g., python-dateutil if needed for datetime parsing)
  - Add exact versions for all transitive dependencies (use pip freeze after venv creation)
  - _Requirements: 12.1, 12.2, 12.3_

- [x] 4. Create README.md skeleton with sections
  - Add "How to Run" section with step-by-step commands from checkout to trained model
  - Add "Feature Engineering" section (placeholder; filled in Phase 7)
  - Add "Evaluation" section (placeholder; filled in Phase 7)
  - Add "Model Artifact" section describing models/ directory and joblib usage
  - Add "Production Gaps" section (placeholder; filled in Phase 7)
  - Add "Confidence & Limitations" section (placeholder; filled in Phase 7)
  - Add "Python Version" stating Python 3.11 is required
  - _Requirements: 18.1, 18.2, 19.1, 19.2, 20.1, 20.2_

- [x] 5. Document environment setup and reproducibility
  - Create or reference `.python-version` file (or note Python 3.11 in README)
  - Document path configuration: use relative paths with env var fallbacks (DATA_PATH, MODEL_PATH, OUTPUT_PATH)
  - Add a section to README explaining how to set env vars if non-default paths needed
  - _Requirements: 13.3, 14.3, 14.4_

---

## Phase 2: Feature Engineering — Raw Column Parsers

- [x] 6. Create src/training/features.py module with parse_event_ts function
  - Extract time-based features: hour_of_day, day_of_week, is_weekend, day_of_month, unix_epoch_days
  - Input: ISO 8601 timestamp string or NaN/None
  - Output: Dict with 5 keys; numeric values or NaN on parse failure
  - Use `pd.to_datetime()` for parsing; wrap in try/except to catch invalid formats
  - Return consistent NaN dict on any error (never raise exception)
  - Add type hints: `def parse_event_ts(ts_str: Union[str, None]) -> Dict[str, Union[float, int]]:`
  - Add docstring explaining input format, output keys, and error handling
  - _Requirements: 1.1, 2.2, 2.4, 3.1, 3.3_

- [x] 7. Create parse_sensor_payload function in features.py
  - Extract sensor features from JSON: sensor_count, mean_of_means, mean_of_stds, stdev_of_means, max_std, min_std
  - Extract sensor presence flags: has_accelerometer, has_gyroscope, has_gps, has_compass
  - Input: JSON string (valid, truncated, malformed) or NaN/None
  - Output: Dict with 10 keys; numeric values or NaN on parse failure
  - Parse JSON safely with `json.loads()` in try/except; validate structure
  - Return NaN dict on any error (never raise)
  - Add type hints and docstring
  - _Requirements: 1.2, 2.1, 2.3, 2.4, 2.5, 3.1, 3.3_

- [x] 8. Create parse_permissions function in features.py
  - Extract permission features: permission_count, has_location, has_sms, has_contacts, has_camera, has_microphone, has_storage_read, has_phone_state, dangerous_permission_count
  - Input: Semicolon-separated permission string or NaN/None
  - Output: Dict with 9 keys; numeric values or defaults on failure
  - Split on semicolon, uppercase, check against dangerous permission set
  - Return NaN dict on any error (never raise)
  - Add type hints and docstring
  - _Requirements: 1.3, 2.3, 2.4, 2.5, 3.1, 3.3_

- [x] 9. Create parse_client_ua function in features.py
  - Extract UA features: app_version_major, app_version_minor, build_channel_code, os_family_code
  - Input: Client UA string (various formats) or NaN/None
  - Output: Dict with 4 keys; numeric values (-1 for unknown)
  - Use regex to extract version numbers; normalize OS family and build channel
  - Return -1 for unknown fields (not NaN, as -1 is meaningful for version)
  - Support multiple UA formats: `gcapp-4.0.8-STABLE`, `GCApp/3.1.1 (os_c; build=stable)`, etc.
  - Return consistent dict on any error (never raise)
  - Add type hints and docstring
  - _Requirements: 1.4, 2.4, 2.5, 3.1, 3.3_

---

## Phase 3: Custom Transformers & Pipeline Construction

- [x] 10. Create src/training/transformers.py with custom transformer classes
  - Implement `EventTsTransformer(BaseEstimator, TransformerMixin)`: fit is no-op, transform applies parse_event_ts to 'event_ts' column
  - Implement `SensorPayloadTransformer`: fit is no-op, transform applies parse_sensor_payload to 'sensor_payload' column
  - Implement `PermissionsTransformer`: fit is no-op, transform applies parse_permissions to 'granted_permissions' column
  - Implement `ClientUATransformer`: fit is no-op, transform applies parse_client_ua to 'client_ua' column
  - Each transformer uses `pd.Series.apply()` to call parser on each row; stacks results with `pd.json_normalize()`
  - Add docstrings and type hints
  - _Requirements: 3.4, 4.2_

- [x] 11. Create src/training/pipeline_builder.py with build_pipeline function
  - Import transformers and features module
  - Construct ColumnTransformer for raw columns (EventTsTransformer, SensorPayloadTransformer, PermissionsTransformer, ClientUATransformer)
  - Define numeric columns using the actual CSV (noise included only if selected): handshake_ms, retry_count, sensor_consistency, session_duration_s, process_count, battery_level, etc.
  - Define categorical columns: connection_type, os_family, app_build_channel
  - Add SimpleImputer step: mean for numeric, most_frequent for categorical
  - Add StandardScaler step (only numeric columns)
  - Add LogisticRegression classifier with class_weight='balanced', random_state=42, max_iter=1000
  - Return unfitted Pipeline object
  - Add docstring explaining pipeline structure and design rationale
  - _Requirements: 4.1, 4.2, 4.3, 6.1_

- [x]* 11.1 Write property test for pipeline feature count invariant
  - **Property 10: Feature Count Invariant** — Fitted pipeline transform produces 50 baseline features plus any retained noise columns (from all sources: raw, existing numeric, categorical)
  - Create small sample training data; fit pipeline; check transform output shape
  - Repeat with different random seeds to verify consistency
  - _Requirements: 4.1, 7.1_

---

## Phase 4: Data Loading & Preprocessing

- [x] 12. Create data loading and analysis functions
  - Create `load_training_data(data_path='.')` function that reads sessions_train.csv
  - Log data shape, column names, data types, missing value counts
  - Verify required columns exist
  - Identify missing values in sensor_consistency and battery_level (log percentages)
  - Return DataFrame without modification (read-only)
  - Add error handling for missing file; raise informative error
  - Use logging module instead of print
  - _Requirements: 7.1, 15.1_

- [x] 13. Create noise column analysis function
  - Create `analyze_noise_columns(X, y)` function that computes:
    - Pearson correlation of noise_a, noise_b, noise_c with target label
    - Permutation importance of each noise column using fitted LogisticRegression
  - Decide: exclude feature if `abs(correlation) < 0.01 AND average-precision decrease < 0.01`
  - Log decision and evidence for each noise column
  - Save results to `output/noise_analysis.json`
  - Return list of features to exclude
  - _Requirements: 17.1, 17.2, 17.3_

---

## Phase 5: Model Training & Evaluation

- [x] 14. Create src/training/train.py training script (main entry point)
  - Set random seeds: `np.random.seed(42)`, `random.seed(42)`, `random_state=42` in all sklearn components
  - Load training data using load_training_data()
  - Keep one input DataFrame; select raw/numeric/categorical columns inside the pipeline
  - Analyze noise within each training fold; repeat on full data for the final artifact
  - Build pipeline using build_pipeline()
  - Perform GroupKFold(n_splits=5) cross-validation grouped by account_id
  - For each fold: fit pipeline on training fold, predict on validation fold
  - Compute metrics for each fold: precision, recall, F1, ROC-AUC, PR-AUC
  - Log metrics for each fold and compute mean ± std
  - Refit pipeline on full training data
  - Save fitted pipeline to `models/suspicious_sessions.joblib` using joblib.dump()
  - Save metadata to `models/suspicious_sessions.metadata.json`
  - Log all steps using logging module
  - Exit with status 0 on success, non-zero on failure
  - _Requirements: 5.1, 5.2, 5.3, 5.4, 6.1, 6.2, 6.3, 6.4, 8.1, 8.2, 8.3, 8.4, 11.1, 15.1, 15.2, 15.3, 15.4_

- [x] 15. Implement metadata file generation
  - Create function that constructs metadata JSON with:
    - model_name, training_date (ISO 8601), Python version
    - Library versions (pandas, numpy, scikit-learn, joblib, hypothesis)
    - random_seed, training_samples, positive_samples, negative_samples
    - cv_strategy (GroupKFold), cv_groups_key (account_id)
    - evaluation_metrics with mean and std for each metric
    - pipeline_steps list
    - features_included list (50 baseline plus retained noise columns)
    - features_excluded list (data-driven subset of noise_a, noise_b, noise_c)
    - artifact_size_mb, training_script, git_commit (if available)
  - Verify JSON is valid and human-readable
  - _Requirements: 10.4, 10.5_

- [x] 16. Set up logging configuration
  - Configure logging in train.py: log level INFO, format includes timestamp and level
  - Log to console and to `output/training.log` file
  - Log Python version, library versions at start
  - Log data loading results (shape, missing values)
  - Log each cross-validation fold (progress)
  - Log evaluation metrics at end
  - Log artifact paths and sizes
  - _Requirements: 15.1, 15.2, 15.3, 15.4, 15.5_

- [x] 17. Create output directories and artifact verification
  - Ensure `models/` directory exists and is committed to Git
  - Ensure `output/` directory exists (or created on first training run)
  - Add .gitkeep files to empty directories
  - Verify artifact file size < 100 MB
  - _Requirements: 10.1, 10.2, 10.3_

---

## Phase 6: Testing Strategy — Unit Tests & Integration

- [x] 18. Create tests/__init__.py and pytest configuration
  - Create `tests/__init__.py` (empty init file)
  - Verify pytest can discover tests in `tests/` directory
  - Create conftest.py if needed for shared fixtures
  - _Requirements: 3.1_

- [x] 19. Implement unit tests for parse_event_ts in tests/test_features.py
  - Test valid timestamp (2024-01-15T14:32:00Z → hour=14, day_of_week in [0,6])
  - Test midnight (hour=23→0 boundary)
  - Test leap year timestamp
  - Test malformed timestamps (various invalid formats)
  - Test None and NaN inputs → all features NaN
  - Test integer input → NaN (type error tolerance)
  - Verify no exceptions raised for any input
  - _Requirements: 2.2, 2.4, 2.5_

- [x] 20. Implement unit tests for parse_sensor_payload in tests/test_features.py
  - Test valid single-sensor JSON
  - Test multi-sensor JSON with realistic structure
  - Test truncated JSON (missing closing brace)
  - Test malformed JSON (invalid syntax)
  - Test empty JSON object ({})
  - Test None and empty string inputs
  - Test non-numeric values in JSON → NaN or default
  - Verify no exceptions raised for any input
  - _Requirements: 2.1, 2.3, 2.4, 2.5_

- [x] 21. Implement unit tests for parse_permissions in tests/test_features.py
  - Test valid permission list (3-5 permissions)
  - Test single permission
  - Test empty string
  - Test malformed separators (double semicolon, leading/trailing semicolon)
  - Test None and NaN inputs
  - Test dangerous permissions are flagged (e.g., CAMERA, SMS)
  - Test permission count matches number of parsed permissions
  - Verify no exceptions raised for any input
  - _Requirements: 2.3, 2.4, 2.5_

- [x] 22. Implement unit tests for parse_client_ua in tests/test_features.py
  - Test multiple UA format variations (at least 3)
  - Test missing version components (only major version, no version)
  - Test unknown OS/build channel
  - Test empty string
  - Test None input
  - Test version extraction accuracy (3.1.1 → major=3, minor=1)
  - Verify all outputs are integers (not NaN)
  - Verify no exceptions raised for any input
  - _Requirements: 2.4, 2.5_

- [x] 23. Implement integration tests for pipeline in tests/test_pipeline.py
  - Create small sample training data (10-20 rows) with all required columns
  - Test pipeline.fit(X, y) succeeds without errors
  - Test pipeline[:-1].transform(X) returns expected shape (10+ features)
  - Test pipeline.predict(X) returns [0, 1] labels
  - Test pipeline.predict_proba(X) returns probabilities [P(0), P(1)] summing to 1
  - Test pipeline handles missing values in sensor_consistency and battery_level
  - _Requirements: 4.4, 4.5_

- [x] 24. Implement artifact save/load roundtrip test
  - Fit a small pipeline on sample data
  - Dump to `output/test_artifact.joblib` using joblib
  - Load the artifact
  - Verify loaded artifact produces identical predictions to original
  - Clean up test artifact file
  - _Requirements: 10.1, 10.2_

---

## Phase 7: Property-Based Testing (via Hypothesis)

- [x] 25. Write property tests for parse_event_ts parser
  - **Property 1: Robustness** — Parser never raises for any input (None, text, valid timestamp, malformed)
  - **Property 2: Range Invariant** — Valid timestamps: hour_of_day ∈ [0,23], day_of_week ∈ [0,6], is_weekend ∈ {0,1}
  - **Property 3: Determinism** — Same input → same output across multiple calls
  - **Property 4: Null Consistency** — Null/NaN input → consistent null response
  - Use hypothesis.strategies to generate timestamps, malformed strings, None, integers, etc.
  - Run at least 100 examples to find edge cases
  - _Requirements: 2.4, 2.5, 3.5_

- [x] 26. Write property tests for parse_sensor_payload parser
  - **Property 3: Robustness** — Parser never raises for any input (None, text, truncated JSON, valid JSON)
  - **Property 4: Range Invariant** — Valid payloads: sensor_count ≥ 0, means may be negative; stds >= 0, max_std ≥ min_std, flags ∈ {0,1}
  - **Property 5: Consistency** — Extracted flags match detected sensors (e.g., if accelerometer in JSON, has_accelerometer=1)
  - **Property 8: Determinism** — Same input → same output
  - Generate valid JSON structures, truncated payloads, random text
  - _Requirements: 2.3, 2.5, 3.5_

- [x] 27. Write property tests for parse_permissions parser
  - **Property 5: Robustness** — Parser never raises for any input (None, empty, malformed separators, text)
  - **Property 6: Consistency** — permission_count equals nonempty token count; dangerous_permission_count <= permission_count
  - **Property 7: Binary Flags** — All has_* features ∈ {0, 1}
  - **Property 8: Determinism** — Same input → same output
  - Generate random permission lists, edge cases (empty, single perm, duplicates)
  - _Requirements: 2.3, 2.5, 3.5_

- [x] 28. Write property tests for parse_client_ua parser
  - **Property 7: Robustness** — Parser never raises for any input (None, text, various formats, malformed)
  - **Property 8: Type Consistency** — All output values are integers (version, channel code, OS code)
  - **Property 9: Range**: versions are -1 or nonnegative integers; channel/OS codes are -1, 0, 1 or 2
  - **Property 8: Determinism** — Same input → same output
  - Generate various UA strings, test format variations
  - _Requirements: 2.5, 3.5_

- [x]* 29. Implement comprehensive PBT suite in tests/test_features_pbt.py
  - Set hypothesis settings: max_examples=100, deadline=None (testing robustness, not speed)
  - Test parse_event_ts with generated timestamps, malformed strings, None, integers
  - Test parse_sensor_payload with valid JSON, truncated JSON, random text
  - Test parse_permissions with generated permission lists, malformed separators
  - Test parse_client_ua with various UA formats, random text
  - For each parser: verify returns expected dict structure, all values numeric/NaN, no exceptions
  - _Requirements: 2.4, 2.5, 3.5_

- [x]* 30. Test parser determinism via PBT
  - For each parser and 50 random inputs: call parser twice with same input, verify identical output
  - Hypothesis will generate diverse input types (strings, integers, None, Unicode, etc.)
  - _Requirements: 3.4, 8.1_

- [x]* 31. Test range invariants via PBT
  - Generate many valid timestamps and verify extracted features fall in expected ranges
  - Generate many valid JSON sensors and verify extracted standard deviations are non-negative and flags/counts consistent
  - Generate many valid permission lists and verify counts and flags are correct
  - _Requirements: 1.1, 1.2, 1.3_

---

## Phase 8: Documentation & README Completion

- [x] 32. Complete "How to Run" section in README.md
  - Step 1: Clone repo and cd into directory
  - Step 2: `make install` (create venv, install dependencies)
  - Step 3: `make train` (run training pipeline, produces models/suspicious_sessions.joblib)
  - Step 4: `make test` (run pytest suite)
  - Step 5: Verify artifact exists and is under 100 MB
  - Explain what each command does and what output to expect
  - Note any prerequisites (Python 3.11, make, internet connection for pip)
  - _Requirements: 11.1, 14.1, 15.1_

- [x] 33. Complete "Feature Engineering" section in README.md
  - Explain event_ts → hour_of_day, day_of_week, is_weekend, day_of_month, unix_epoch_days
  - Explain rationale: time-of-day patterns, bot/attack timing signals
  - Explain sensor_payload → sensor_count, mean statistics, presence flags
  - Explain rationale: legitimate devices have consistent sensors; bots have artificial uniformity
  - Explain granted_permissions → permission_count, dangerous permission flags
  - Explain rationale: legitimate apps request minimal permissions; spyware over-requests
  - Explain client_ua → version, OS, build channel normalization
  - Explain rationale: spoofed/malformed UA strings indicate bots
  - Document error handling: parser returns NaN/defaults on malformed input
  - _Requirements: 1.1, 1.2, 1.3, 1.4, 18.1, 18.2_

- [x] 34. Complete "Evaluation" section in README.md
  - Explain GroupKFold cross-validation by account_id
  - Explain why account-grouped: prevents data leakage, reflects real-world scenario (Part 2 uses different accounts)
  - Report evaluation metrics: precision, recall, F1, ROC-AUC, PR-AUC with mean ± std across 5 folds
  - Interpret each metric: precision = positive predictive value, recall = sensitivity, F1 = harmonic mean, PR-AUC = best for imbalanced
  - Document class imbalance strategy: class_weight='balanced'
  - State expected performance on new, unseen accounts (based on cross-validation results)
  - _Requirements: 5.1, 5.2, 5.3, 5.4, 6.1, 6.2, 6.3, 6.4, 19.1, 19.2, 19.3, 19.4_

- [x] 35. Complete "Model Artifact" section in README.md
  - Describe models/ directory structure and contents
  - Explain joblib serialization format
  - Show code example: `import joblib; pipeline = joblib.load('models/suspicious_sessions.joblib'); predictions = pipeline.predict(X)`
  - Explain what .metadata.json contains and its purpose
  - Note artifact is committed to Git and versioned alongside code
  - _Requirements: 10.1, 10.2, 10.3, 10.4_

- [x] 36. Complete "Production Gaps" section in README.md
  - List features NOT included (feature store, drift detection, A/B testing, batch predictions, model versioning, explainability)
  - Explain why each was skipped for Part 1 (scope, time, complexity)
  - Describe what would be needed for 100x volume (distributed training, Kafka/Flink, feature store, monitoring)
  - Note modularity helps reuse, but Spark/distributed migration requires explicit engineering
  - _Requirements: 20.1_

- [x] 37. Complete "Confidence & Limitations" section in README.md
  - Author states at least one specific weakness (e.g., "sensor payload JSON parsing assumes expected structure; unexpected sensor types may not be detected")
  - Document assumption about OS family encoding (os_a, os_b, os_c)
  - Document assumption about dangerous permission set (Android-based; may need adjustment for other platforms)
  - Note logistic regression baseline; more complex model may improve but not explored due to time/focus trade-off
  - Acknowledge noise column exclusion is data-driven but based on training data only; may differ in production
  - _Requirements: 20.1, 20.2, 20.3_

- [x] 38. Add architecture diagram to README.md (ASCII or text)
  - Show flow: Input CSV → Raw Columns → Feature Parsers → Transformers → Imputation → Scaling → LogisticRegression → Prediction
  - Show artifact file (joblib) and metadata (JSON) as outputs
  - Show cross-validation structure (5 folds by account_id)
  - _Requirements: 4.1_

---

## Phase 9: Makefile & End-to-End Verification

- [x] 39. Test `make install` from clean checkout
  - Create a new temporary directory
  - Clone repo into it (or copy files)
  - Run `make install`
  - Verify .venv directory created
  - Verify pip install succeeded
  - Verify all dependencies installed (check with `pip list`)
  - _Requirements: 13.1, 13.3, 13.4_

- [x] 40. Test `make train` from clean checkout
  - From the temporary directory (after make install)
  - Run `make train`
  - Verify training completes without errors
  - Verify `models/suspicious_sessions.joblib` created and < 100 MB
  - Verify `models/suspicious_sessions.metadata.json` created with valid JSON
  - Verify `output/training.log` created with logging output
  - Verify metrics printed and saved
  - _Requirements: 11.1, 11.2, 11.3, 11.4, 11.5_

- [x] 41. Test `make test` from clean checkout
  - From the temporary directory
  - Run `make test`
  - Verify all unit tests pass
  - Verify all property-based tests pass (100 iterations per property)
  - Verify integration tests pass
  - Verify pytest coverage report generated
  - _Requirements: 11.1, 11.2_

- [x] 42. Test `make clean` target
  - Run `make clean`
  - Verify `output/` directory is empty
  - Verify `models/` directory still contains artifact (not deleted)
  - Verify `__pycache__` and `.pytest_cache` removed
  - _Requirements: 11.1_

---

## Phase 10: Git Commits & History

- [x] 43. Commit project structure and configuration
  - Stage: Makefile, requirements.txt, README.md, .gitignore, src/__init__.py, tests/__init__.py, models/.gitkeep, output/.gitkeep
  - Commit message: "Initial project structure and configuration"
  - _Requirements: None (meta-task)_

- [x] 44. Commit feature parser implementations
  - Stage: src/training/features.py (all four parsers)
  - Commit message: "Implement robust feature parsers for raw columns (event_ts, sensor_payload, permissions, client_ua)"
  - _Requirements: 1.1, 1.2, 1.3, 1.4, 2.1, 2.2, 2.3, 2.4, 2.5, 3.1, 3.2, 3.3_

- [x] 45. Commit transformer classes and pipeline builder
  - Stage: src/training/transformers.py, src/training/pipeline_builder.py
  - Commit message: "Implement custom transformers and scikit-learn Pipeline builder"
  - _Requirements: 3.4, 4.1, 4.2, 4.3, 6.1_

- [x] 46. Commit training script and utilities
  - Stage: src/training/train.py, src/training/data_loading.py (if separated), utility functions for logging/metadata
  - Commit message: "Implement training script with GroupKFold CV, logging, and artifact serialization"
  - _Requirements: 5.1, 5.2, 5.3, 5.4, 6.1, 8.1, 8.2, 8.3, 8.4, 10.1, 10.2, 10.3, 10.4, 15.1, 15.2, 15.3, 15.4_

- [x] 47. Commit unit tests and integration tests
  - Stage: tests/test_features.py, tests/test_pipeline.py
  - Commit message: "Add unit and integration tests for parsers, transformers, and pipeline"
  - _Requirements: None (test code)_

- [x] 48. Commit property-based tests
  - Stage: tests/test_features_pbt.py
  - Commit message: "Add property-based tests for parser robustness, determinism, and range invariants"
  - _Requirements: None (test code)_

- [x] 49. Commit trained model artifact
  - Stage: models/suspicious_sessions.joblib, models/suspicious_sessions.metadata.json
  - Commit message: "Add trained model artifact (Part 1 training completion)"
  - _Requirements: 10.1, 10.2, 10.3, 10.4, 10.5_

- [x] 50. Commit final README documentation
  - Stage: README.md (final version with all sections complete)
  - Commit message: "Complete README with feature engineering, evaluation, and production gap documentation"
  - _Requirements: 18.1, 18.2, 18.3, 19.1, 19.2, 19.3, 19.4, 20.1, 20.2, 20.3_

---

## Phase 11: Optional/Nice-to-Have Tasks

- [x]* 51. Add CLI arguments to train.py
  - Add optional arguments: --data-path (default: project root), --model-path (default: models/), --seed (default: 42)
  - Use argparse or Click
  - Update README with example usage

- [x]* 52. Add data validation and schema checks
  - Verify required columns exist in training data
  - Check data types match expectations
  - Log validation results at start of training
  - Raise error if validation fails

- [x]* 53. Generate feature importance ranking
  - Extract logistic regression coefficients after training
  - Rank features by absolute coefficient magnitude
  - Save to output/feature_importance.json
  - Plot or list in training log

- [x]* 54. Create sample predictions report
  - After training, score a small sample of training data
  - Show session_id, actual_label, predicted_label, risk_score
  - Include a few correct predictions and a few incorrect ones
  - Save to output/sample_predictions.csv

- [x]* 55. Add performance benchmarking
  - Measure training time for full pipeline
  - Measure prediction latency (per-record and batch)
  - Log results to output/performance_report.json
  - Compare predictions speed vs data loading time

---

## Notes

### Testing Strategy

**Property-Based Testing** is applied to pure parser functions because:
- Parsers are deterministic (same input → same output)
- Input space is large (infinite possible timestamps, JSON strings, etc.)
- Edge cases are common (truncated JSON, leap years, format variations)
- Hypothesis library will generate 100+ test cases and shrink failures to minimal examples

**Unit Testing** complements PBT by:
- Testing specific known cases (edge cases the author identified)
- Testing integration with pandas/numpy
- Testing error messages and logging

### Task Dependencies & Parallelization

**Linear Dependencies:**
- Phase 1 (setup) → Phase 2 (parsers) → Phase 3 (transformers) → Phase 4-5 (training)
- Phase 2-5 → Phase 6 (testing)
- Phase 1-7 → Phase 9 (git commits)

**Can Parallelize:**
- Implementing individual parsers (6, 7, 8, 9) can proceed in parallel once Phase 1 is done
- Implementing unit tests (19-24) can run in parallel with Phase 5 training work
- Documentation writing (28-34) can proceed in parallel with implementation
- Makefile verification (35-38) only needs Phase 1-5 complete

### Estimated Time per Task

- Phase 1 (setup): 10-15 min total
- Phase 2 (parsers): 60-90 min (4 parsers × 15-20 min each)
- Phase 3 (transformers/pipeline): 30-45 min
- Phase 4 (data loading): 15-20 min
- Phase 5 (training script): 45-60 min
- Phase 6 (unit/integration tests): 60-90 min
- Phase 7 (property-based tests): 45-60 min
- Phase 8 (documentation): 30-45 min
- Phase 9 (verification): 20-30 min
- Phase 10 (git commits): 15-20 min
- **Total: 5-6 hours** for full implementation

---

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1", "2", "3", "4", "5"] },
    { "id": 1, "tasks": ["6", "7", "8", "9"] },
    { "id": 2, "tasks": ["10", "11"] },
    { "id": 3, "tasks": ["11.1"] },
    { "id": 4, "tasks": ["12", "13"] },
    { "id": 5, "tasks": ["14", "15", "16"] },
    { "id": 6, "tasks": ["17"] },
    { "id": 7, "tasks": ["18", "19", "20", "21", "22", "23", "24"] },
    { "id": 8, "tasks": ["25", "26", "27", "28"] },
    { "id": 9, "tasks": ["29", "30", "31"] },
    { "id": 10, "tasks": ["32", "33", "34", "35", "36", "37", "38"] },
    { "id": 11, "tasks": ["39", "40", "41", "42"] },
    { "id": 12, "tasks": ["43", "44", "45", "46", "47", "48", "49", "50"] },
    { "id": 13, "tasks": ["51", "52", "53", "54", "55"] }
  ]
}
```

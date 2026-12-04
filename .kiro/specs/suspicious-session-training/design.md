# Design: Suspicious Session Training (Part 1)

## Architecture and interfaces

Use the actual 25-column sessions_train.csv schema. IDs are for identity/grouping only; label is the binary target. All feature preprocessing and LogisticRegression live in one sklearn Pipeline, serialized with joblib. Parsers and sklearn-compatible transformers are importable under src.training for future serving reuse.

- `load_training_data(data_path='.')`: directory or CSV path; validate required columns, binary labels, numeric types/finite values and at least five non-null account groups; return the unmodified DataFrame. Log shape, dtypes and missing percentages.
- `build_pipeline(noise_columns_exclude=None, seed=42)`: None excludes all three noise columns; an explicit list excludes that subset. Return an unfitted Pipeline. Use `pipeline[:-1].transform(X)` for features, `predict(X)` for labels and `predict_proba(X)[:, 1]` for risk scores.
- `analyze_noise_columns(X, y, seed=42, output_path=None)`: select noise exclusions with account-grouped holdout evidence inside the supplied training partition.
- `train(data_path='.', model_path='models', output_path='output', seed=42)`: run grouped CV, refit all data, write reports/artifacts and return pipeline/metadata.
- CLI flags override environment values DATA_PATH, MODEL_PATH and OUTPUT_PATH, then relative defaults. --seed defaults to 42. Nonzero exit on error.

## Feature contract

| Source | Features | Count |
|---|---|---:|
| event_ts | UTC hour, weekday, weekend, day of month, epoch days | 5 |
| sensor_payload | Count; mean of means/stds; std of means; max/min std; accelerometer, gyro, GPS, compass flags | 10 |
| granted_permissions | Count; location, SMS, contacts, camera, microphone, storage read, phone state flags; dangerous count | 9 |
| client_ua | Major/minor version; channel and OS code | 4 |
| Existing numeric | handshake_ms, retry_count, sensor_consistency, session_duration_s, scan_duration_ms, visible_network_count, battery_level, storage_free_ratio, ram_used_ratio, process_count, step_ratio, hour_of_day | 12 |
| Categorical | connection_type: cellular/ethernet/unknown/wifi; os_family: os_a/os_b/os_c; app_build_channel: beta/internal/stable | 10 one-hot |
| Noise | Each retained noise_a/noise_b/noise_c | 0–3 |

**Total: 50 baseline features plus retained noise columns.** This corrects the earlier 48-feature assumption, nonexistent numeric columns, and undercounted categorical vocabulary. Supplied hour_of_day is retained separately from timestamp-derived hour through transformer-prefixed names. Feature names/count are taken from the fitted preprocessor, never hard-coded in metadata.

Each parser accepts arbitrary malformed/null input and returns a fixed dictionary, never raises. Timestamp/sensor/permission failures return NaN; UA unknown fields use -1. Datetime parsing uses UTC. Sensor means may be negative; nonfinite statistics and negative deviations/variance are skipped. Convert var via square root, use population std across sensor means. Sensor count/presence include dictionary-shaped sensor entries; without any usable means or stds, return all NaN. Aliases include acc/accel, gyro/rot, mag; malformed or non-object JSON returns null features. Permission count includes repeated nonempty tokens; dangerous count counts unique dangerous names. UA codes are OS a/b/c=0/1/2, stable/beta/dev-debug-internal=0/1/2, unknown=-1. Version integers are nonnegative without an artificial 99 cap.

Parser transformers use no-op fit, rowwise parsing and a deterministic ordered numeric matrix. Each numeric branch imputes means, preserves all-missing columns with zero fill, then scales. Categorical mode imputation precedes fixed-vocabulary full one-hot with unknown values ignored. Classifier: LogisticRegression(class_weight='balanced', random_state=seed, max_iter=1000).

## Leakage control and evaluation

Seed Python, NumPy and sklearn operations. Use five-fold GroupKFold(account_id). For each outer training split, run a 25% GroupShuffleSplit holdout to fit an all-noise candidate pipeline and measure each noise column's permutation decrease in average precision (five repeats). Exclude only if abs(training-partition Pearson correlation) < .01 AND mean AP decrease < .01. Undefined correlation of a constant column is treated as zero. The importance threshold is absolute AP, not normalized importance share. Noise names alone never justify dropping them.

Fit the selected complete pipeline only on the outer training fold; score untouched validation accounts. Fail clearly when either class is absent in a required partition. Report precision, recall and F1 at threshold .5, ROC-AUC and PR-AUC defined as average_precision_score. Summarize fold means and population std. Recompute selection on all labelled data and refit for delivery. Do not tune against stream_sessions.csv.

## Outputs and reproducibility

- models/suspicious_sessions.joblib: complete fitted Pipeline, under 100 MB.
- models/suspicious_sessions.metadata.json: UTC date, Python/library versions, seed/sample counts, CV strategy, metrics, feature names/count/exclusions, pipeline steps, size, training script and Git HEAD at training time.
- output/: training.log, metrics.json, noise_analysis.json, feature_importance.json, sample_predictions.csv and performance_report.json.

Coefficient ranking is descriptive, not causal. Prediction examples come from training data and are labelled as illustrative. Benchmark includes full training/report preparation time, batch prediction time and individual mean/p95 latency. Logs include versions, schema/missingness, selection evidence, fold progress, summary and artifact location/size. Output/model directories are created as needed. Same inputs/environment/seed imply repeatable predictions and metrics; dates, timings, cross-platform bytes are not promised identical.

## Verification and limits

Unit tests cover calendar boundaries, malformed sensors/types, permissions and multiple UA formats. Hypothesis uses at least 100 examples per generated property: fixed output schema/types, robustness, determinism (NaN-aware), valid ranges, sensor/permission consistency and pipeline feature count. Integration tests cover missing/unknown categories, all-missing branches, grouped splits, validation, training reports and joblib roundtrip. Clean-copy make install/train/test/clean verifies deployment instructions and preservation of models/data.

Part 2 streaming is outside this implementation. Synthetic grouped CV cannot establish future real-world performance; epoch features, account distribution, heuristic parsing and uncalibrated weighted scores remain risks. Feature stores, monitoring, registry, A/B testing and streaming failure/backpressure handling are future work. Distributed migration requires explicit implementation and benchmarking rather than automatic sklearn portability.

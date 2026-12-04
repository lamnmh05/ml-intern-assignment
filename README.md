# Suspicious Session Training — Part 1

Account-grouped logistic regression baseline for `sessions_train.csv`. Training and a reusable scoring artifact are implemented. Part 2 streaming remains future work; there is no `make stream` target.

## How to run

Prerequisites: Python **3.11**, GNU Make, Git, internet access for installation. On Windows install GNU Make separately; Git Bash alone does not provide it.

```sh
git clone <repository-url>
cd ml-intern-assignment
make install
make train
make test
```

`make install` creates `.venv`, installs exact dependency pins, and runs `pip check`. If `python` is not Python 3.11 use `make install PYTHON=python3.11` or `make install PYTHON="py -3.11"` on Windows. `make train` prints five CV fold results and a summary, then saves:

| File | Contents |
|---|---|
| `models/suspicious_sessions.joblib` | Complete fitted sklearn Pipeline |
| `models/suspicious_sessions.metadata.json` | Versions, seed, feature names/count, CV metrics, timestamp and source revision |
| `output/training.log` | Console/file logs: schema, missingness, fold progress and metrics |
| `output/metrics.json` | Per-fold results and mean/std |
| `output/noise_analysis.json` | Correlation and grouped holdout permutation evidence |
| `output/feature_importance.json` | Coefficients sorted by absolute magnitude |
| `output/sample_predictions.csv` | Up to 10 correct and 10 incorrect training predictions |
| `output/performance_report.json` | Training/report time, batch time, individual mean/p95 latency |

`make test` runs unit, integration and Hypothesis tests with coverage. `make clean` removes generated output and project caches, preserving models, source data and virtualenv. Success exits 0; training failures exit nonzero and are logged. The model and metadata are versioned so loading requires no retraining.

### Configuration and CLI

CLI arguments override environment variables, which override defaults:

| CLI | Environment | Default |
|---|---|---|
| `--data-path` | `DATA_PATH` | `.`: directory containing sessions_train.csv, or a CSV path |
| `--model-path` | `MODEL_PATH` | `models`: directory |
| `--output-path` | `OUTPUT_PATH` | `output`: directory |
| `--seed` | — | `42` |

```sh
.venv/bin/python -m src.training.train --data-path . --model-path models --output-path output --seed 42
```

On PowerShell use `.\.venv\Scripts\python.exe` instead. Set environment variables with `$env:DATA_PATH="."` on PowerShell or `export DATA_PATH=.` on POSIX. Relative paths resolve from the current working directory. Input CSVs are read-only. Missing required columns, invalid numeric values/labels or fewer than five account groups fail validation.

## Feature engineering

The actual CSV schema defines features; absent columns are not manufactured. IDs and label never enter the classifier.

| Source | Representation | Count |
|---|---|---:|
| event_ts | UTC hour, weekday, weekend, day of month, epoch days | 5 |
| sensor_payload | Count, mean of means/stds, std of means, max/min std, four presence flags | 10 |
| granted_permissions | Count, seven permission flags, dangerous count | 9 |
| client_ua | Major/minor version, channel and OS codes | 4 |
| Existing numeric | Timing, counts, consistency, battery/storage/RAM/step ratios, supplied hour | 12 |
| Categorical | Full one-hot: 4 connection types, 3 OS families, 3 channels | 10 |
| Noise | One per retained noise column | 0–3 |

Baseline: **50 features**, plus retained noise columns. The original 48-feature spec had incorrect schema/count assumptions and is amended. Supplied `numeric__hour_of_day` stays separate from timestamp-derived hour; differences may reflect upstream inconsistencies.

Time features capture activity patterns; epoch days can capture collection drift and extrapolate poorly. Sensor variability/coverage can expose artificial readings. Aliases include accel/acc, gyro/rot and mag; `var` becomes sqrt(var). Means may be negative. Invalid/nonfinite statistics are skipped; negative std/variance is invalid. If no usable means or stds remain, all sensor features are missing. Sensor count/presence include dictionary-shaped entries even if their statistics are unusable. Truncated/non-object JSON returns missing features.

Permissions accept short dataset names and Android-style names. Count includes repeated nonempty tokens; dangerous count uses unique names. Permission flags can expose suspicious privilege combinations. This conceptual Android dangerous set needs review on other platforms. UA heuristics normalize inconsistent strings: OS codes os_a=0, os_b=1, os_c=2; channels stable=0, beta=1, dev/debug/internal=2. Unknown components are -1. Parsed version integers are not capped at 99. A malformed UA may be informative but is not proof of abuse.

Importable pure parsers return fixed dictionaries and tolerate null/malformed input. Numeric/parser outputs use training-fold mean imputation then StandardScaler; entirely missing columns are preserved and filled with zero. Categorical values use most-frequent imputation, fixed vocabularies and full one-hot encoding; unseen categories encode as zero within that category.

Noise exclusion requires **both** abs(Pearson correlation) < 0.01 and permutation importance < **0.01 absolute average-precision decrease**, with five repeats. Undefined correlation for constant columns is treated as zero. Selection uses a 25% account-grouped holdout inside each outer training fold; it repeats on all data for final refit. Outer validation labels never influence selection. Results/evidence appear in noise_analysis.json and metadata.

## Evaluation

Five-fold GroupKFold holds out whole accounts, matching the unseen-account scenario. Every fold independently fits selection, imputation, scaling and classification. Final refit uses all labelled data. A fold/inner holdout lacking both labels fails explicitly.

LogisticRegression uses class_weight='balanced', max_iter=1000 and seed 42. Precision measures the fraction of flagged sessions that are positive; recall measures the fraction of positives caught; F1 is their harmonic mean. They use threshold 0.5. ROC-AUC uses continuous rankings. **PR-AUC means sklearn average precision**, useful for the approximately 4.2% positive class. Reported std is population std over folds, not a confidence interval. There is no threshold optimization/model search. Weighted scores are risk rankings, not established calibrated probabilities.

Measured five-fold results (mean +/- population std):

| Metric | Mean | Std |
|---|---:|---:|
| precision | 0.3818 | 0.2986 |
| recall | 0.6780 | 0.3402 |
| f1 | 0.4673 | 0.3445 |
| roc_auc | 0.9316 | 0.0805 |
| pr_auc | 0.5888 | 0.4326 |

The large fold variation makes the average a weak estimate for any particular new account population. Account-level label concentration causes strongly different validation prevalences; do not present these scores as a stable production guarantee.

Final model: **51 features**. The stated selection rule retains noise_a (correlation 0.08442; AP importance -0.00095), excludes noise_b (0.00827; -0.00240) and noise_c (0.00121; 0.00074). The negative importance of noise_a raises uncertainty, but its correlation exceeds the predefined exclusion cutoff, so the rule retains it. No post-hoc tuning was applied.

Full evidence is saved in metadata and output/metrics.json.

## Model artifact

```python
import joblib
import pandas as pd
pipeline = joblib.load('models/suspicious_sessions.joblib')
sessions = pd.read_csv('stream_sessions.csv', nrows=5)
risk_scores = pipeline.predict_proba(sessions)[:, 1]
predictions = pipeline.predict(sessions)
features = pipeline[:-1].transform(sessions)
```

Keep importable `src.training` modules and pinned sklearn versions with the artifact. Load only trusted joblib files. The artifact combines preprocessing/classifier and stays below 100 MB. Metadata records actual features, versions, metrics, UTC training date and HEAD at training time, before the artifact commit.

## Architecture

```text
CSV -> schema validation -> 5-fold GroupKFold(account_id)
                                  |
                    training-only noise selection
                                  |
raw columns -> parsers -> mean imputation -> numeric scaling --+
existing numeric ------> mean imputation -> numeric scaling --+-> LogisticRegression
categorical -----------> mode imputation -> full one-hot -----+       |
                                                            held-out metrics
                                  |
                      full-data selection and refit
                                  |
                      joblib pipeline + metadata
```

`src/training/` separates parsers, transformers, pipeline building, data loading, training/reporting and cleanup. `tests/` covers parser examples/generated contracts, feature shape, save/load, validation and end-to-end reports.

## Confidence & limitations

Synthetic data/grouped CV does not establish real-world performance. There is no temporal holdout, so future drift is unmeasured; the model may learn generator patterns. Unknown sensor shapes/aliases lose information; rot-to-gyro is an interpretation. UA parsing is heuristic. Noise choices depend on this data and holdout. Coefficient ranks are associations, not causality; numeric features are standardized but one-hot features are not. Sample predictions are training illustrations, not independent evaluation.

Identical inputs, versions and seeds produce repeatable predictions/metrics in the same environment. Serialization bytes, cross-platform floating point results, timestamps and benchmark times are not guaranteed identical. The baseline is intentionally simple; complex models were not tuned.

## Production gaps

No feature store, drift alerts, model registry, A/B deployments, explanation service, batch-scoring CLI or streaming worker. These add operational complexity beyond Part 1. Production needs calibrated thresholds tied to error costs, quality/drift monitoring, provenance/rollback, temporal validation and reliable serving/backpressure/reject handling.

At 100x volume, benchmark bottlenecks, batch/vectorize parsing/scoring, then consider partitioned/distributed training and Kafka/Flink serving. Custom sklearn transformers require explicit work to port to Spark; modularity does not make migration automatic.

## Verification

Clean-copy `make install`, `make train`, `make test` and `make clean` passed on Windows/Python 3.11.15. The suite has **103 passing tests and 96% coverage**, including 100-example Hypothesis properties. Two training runs produced identical CV summary metrics and exactly matching predictions on 200 comparison rows. Cleanup preserved model, source data and virtualenv hashes. Training completed in approximately 156 seconds; timings vary with hardware. See [.kiro/specs/suspicious-session-training/verification.md](.kiro/specs/suspicious-session-training/verification.md) for evidence. Linux/macOS were not executed in this session.

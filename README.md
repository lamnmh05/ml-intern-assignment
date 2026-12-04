# Suspicious session scoring

A logistic regression baseline served by a bounded CSV replay pipeline. The repository includes the fitted model, its preprocessing, and a reproducible environment. Running the stream does **not** retrain anything.

Input datasets are versioned under `data/`: `sessions_train.csv` for training and `stream_sessions.csv` for replay. All default commands use these locations; no copies at the repository root are needed.

## How to run

### Docker (recommended)

Prerequisites: Git, GNU Make, an internet connection for the first build, and a running Docker Engine/Desktop with the `docker compose` plugin and Linux containers. No host Python, database, broker, credentials, or ports are required. See [prerequisite installation commands](docs/setup.md) if these tools are missing. Docker Desktop's first-run setup is a manual step; complete it before continuing.

From a shell, run these commands in order:

```sh
git clone https://github.com/lamnmh05/ml-intern-assignment.git
cd ml-intern-assignment
docker info
docker compose version
make docker-stream
```

This builds a Python **3.11.15** image, installs exact dependency pins, loads the committed model, and replays the file once at up to 100 records/second. Expect progress every five seconds and a final line containing:

```text
Run completed: read=4430 scored=4430 rejected=0 degraded=8; summary=...
```

Build time depends on network speed; replay may take longer than 45 seconds if scoring cannot keep up. Let it reach EOF. Each run prints its output directory; host files are under `output/stream/<UTC-time>-<run-id>/`:

| File | Inspectable contents |
|---|---|
| `scored_sessions.csv` | `source_row,session_id,risk_score,quality_flags`, one row per scored session |
| `rejected_sessions.jsonl` | Original records and error reasons; empty for the supplied stream |
| `summary.json` | Status, counters, elapsed time, throughput, queue high-water mark, model SHA-256 |

For an automated acceptance check and the test suite, run:

```sh
make docker-verify
make docker-test
```

The verifier replays at full speed and checks all 4,430 IDs in order, finite scores in `[0,1]`, eight degraded records, zero rejects, parity with independent batch inference, and an unchanged model hash. It checks engineering correctness, not prediction quality: stream labels are unavailable.

### Native Python alternative

Prerequisites: Git, GNU Make and Python **3.11** with `venv`/pip. The model was built with 3.11.15; runtime guards reject other minor versions. Native CI pins Windows to 3.11.9 because `actions/setup-python` does not publish a Windows 3.11.15 build; Ubuntu and Docker retain 3.11.15. The model's pinned library versions are identical on both. Run from the repository root after cloning:

```sh
make install PYTHON=python3.11
make stream
make verify-stream
make test
```

On Windows PowerShell use `make install PYTHON="py -3.11"`; the remaining targets are identical. Installation creates `.venv`, installs `requirements.txt`, and runs `pip check`. No environment activation is needed. `make clean` removes generated output and caches, preserving models, data and virtualenv. Docker-created files may require elevated permissions to delete on Linux.

### Configuration

CLI arguments override environment variables, then defaults. Relative paths resolve from the current working directory; run from the repository root.

| CLI option | Environment variable | Default |
|---|---|---|
| `--input` | `STREAM_INPUT` | `data/stream_sessions.csv` |
| `--model` | `STREAM_MODEL` | `models/suspicious_sessions.joblib` |
| `--output-dir` | `STREAM_OUTPUT_DIR` | `output/stream` |
| `--rate` | `STREAM_RATE` | `100` records/second; `0` removes pacing |
| `--queue-size` | `STREAM_QUEUE_SIZE` | `128` records; positive integer |

Native custom run (PowerShell: replace `.venv/bin/python` with `.venv/Scripts/python.exe`):

```sh
.venv/bin/python -m src.streaming --rate 0 --queue-size 16
```

Docker custom run:

```sh
docker compose run --rm -e STREAM_RATE=0 -e STREAM_QUEUE_SIZE=16 stream
```

For host-file overrides, explicitly mount the file and use its **container** path: `docker compose run --rm --volume ./custom.csv:/app/custom.csv:ro -e STREAM_INPUT=custom.csv stream`. Keep container outputs under `/app/output` to preserve them on the host. The verifier is specific to the supplied dataset and always disables pacing.

## Pipeline and engineering decisions

```text
Training CSV -> grouped evaluation -> full-data refit -> versioned joblib + metadata
                                                           |
Stream CSV -> paced producer -> bounded FIFO -> scoring consumer (main thread)
                                                 |         |
                                  committed preprocessing  classifier
                                                 |
                              scored CSV + rejected JSONL + run summary
```

The producer uses Python's CSV reader and never loads the complete file. A single consumer loads the artifact once, preserves source order and writes each result immediately. The existing file order defines arrival order, including records without timestamps. The rate is a maximum, not a throughput guarantee; pacing does not burst to catch up after backpressure. `source_row` is a 1-based CSV record ordinal excluding the header, not necessarily a physical line number.

| Choice | Why this fits; what it trades away |
|---|---|
| In-process bounded queue | Enough for this replay, with minimal setup and explicit backpressure. No durable delivery or process isolation. A synchronous loop would be smaller, but the queue makes ingestion/scoring pressure independently observable. |
| Local CSV/JSONL output | Easy to inspect and compare with held labels. No database setup; no transactional checkpoint or concurrent-writer support. |
| No HTTP service | There is no API caller here. A server/client would add lifecycle, timeout and retry concerns without improving this replay. Add HTTP when request/response scoring is required. |
| No Redis/Kafka | A broker helps with durable replay, independent producers and multiple consumers. This workload does not justify another service and delivery configuration. |
| No Spark/Flink | There are no distributed joins or event-time windows. JVM/cluster setup and porting custom sklearn preprocessing would add substantial work. |

### Failure behavior and assumptions

| Condition | Behavior |
|---|---|
| Bad numeric value, infinity or missing unexpected numeric | Convert to missing, flag the field and use the artifact's learned imputer. Never fit on stream data. |
| Missing timestamp or unusable sensor JSON | Existing parsers return missing features; score with learned imputation and quality flags. Partial sensor statistics retain the training parser's behavior. |
| Empty battery/consistency | Expected missingness, handled as in training; not counted as corruption. |
| Unknown UA, unusable permissions, unseen categories | Parser fallbacks are observable in flags; unseen categorical values use the fitted encoder's all-zero representation. Empty categories use learned mode imputation. |
| Wrong field count, missing session ID, data-related inference failure | Write original record and reason to rejected JSONL; continue. Never invent a score. |
| Missing/duplicate header, missing model columns, unreadable input or unrecoverable CSV quoting | Fail clearly with a nonzero exit. Broken CSV framing cannot reliably identify the next record. The supplied JSON corruption is inside valid CSV framing. |
| Model missing/corrupt/incompatible | Fail before ingestion/output creation. Check metadata versions when present, reject sklearn version warnings, require class `1`, and run a startup inference probe. |
| Consumer falls behind | Queue fills and blocks the producer. Memory is bounded by queue capacity plus active records/model; no records are dropped to maintain rate. Queue high-water values are approximate observations. |
| Writer fails or worker has an unexpected error | Stop producer, join it, close files, attempt a failed summary and exit nonzero. A disk failure may also prevent writing that summary. |
| Ctrl+C / SIGTERM | Stop ingestion, drain accepted records and close files. Summary is `interrupted`; CLI exits 130/143 respectively. Windows event-based drain and Linux SIGINT are tested. |
| Abrupt process/host crash | The queue is lost. Per-record flushing improves visibility but is not an fsync/durability guarantee. Restart creates a new run and replays the source. No checkpoint, deduplication or exactly-once claim. |

For completed/interrupted runs, `read = scored + rejected`; `read` counts records accepted into the queue. `degraded` is a subset of `scored`, counted once per record regardless of flag count. No scored records from a nonempty source is a failed run. A header-only file completes with zero records. Logs report counters without full payloads.

The eight corrupt records still have enough usable fields to score. Mean imputation matches training and avoids dropping sessions, but it can obscure genuine risk; flags allow downstream review. Scores are **risk rankings**, not validated calibrated probabilities or an automatic blocking policy.

### Artifact lifecycle

Optional native `make train` (after `make install`) replaces the artifact after evaluation and full-data refit. It writes `models/suspicious_sessions.joblib` plus metadata containing versions, features, metrics, seed and training revision. Commit both together after review. Docker copies these files and the importable `src.training` transformers into the image; native serving loads the same files. A new model requires restarting the worker/rebuilding the image. Each run records the exact model hash. Load only trusted joblib artifacts.

## Model and feature engineering

Logistic regression (`class_weight='balanced'`, `max_iter=1000`, seed 42) is a deliberate baseline: it is inspectable and leaves engineering time for serving/reproducibility. No model search, threshold tuning or hyperparameter optimization was performed.

| Raw source | Features and rationale |
|---|---|
| `event_ts` | Five UTC calendar/epoch-day features for activity patterns and collection drift. Absolute time may extrapolate poorly. |
| `sensor_payload` | Ten coverage/presence/variability summaries. Normalize aliases such as accel/acc, gyro/rot and mag; convert variance to standard deviation. Useful for artificial or inconsistent readings. |
| `granted_permissions` | Nine permission count/flag features exposing privilege combinations; the conceptual Android dangerous set requires platform review. Token count preserves repeats; dangerous count uses unique names. |
| `client_ua` | Four normalized version/channel/OS features instead of sparse raw strings. Unknown components are `-1`; parsing remains heuristic. |
| Existing columns | Twelve numeric features, ten fixed one-hot categorical features, and retained noise columns. IDs and label are excluded. Supplied hour stays separate from timestamp-derived hour to preserve possible upstream inconsistencies. |

Numeric and parsed outputs use training-fold mean imputation and standardization; entirely missing features are retained and filled with zero. Categories use mode imputation and fixed-vocabulary one-hot encoding. Serving repairs malformed numeric representations but reuses learned transformations unchanged.

The final artifact has **51 features**: 50 baseline plus `noise_a`. Noise exclusion requires both `abs(Pearson correlation) < 0.01` and permutation importance below 0.01 absolute average-precision decrease, using five repeats. Selection uses a 25% grouped holdout inside each outer training fold; final selection/refit uses all labelled data. Validation labels never influence selection.

The rule retains `noise_a` (correlation 0.08442, AP importance -0.00095), excluding `noise_b` (0.00827, -0.00240) and `noise_c` (0.00121, 0.00074). Negative importance makes the retained noise feature questionable, but the predefined rule was preserved rather than adjusted after seeing results.

### Evaluation and confidence

Five-fold **GroupKFold by account** holds out whole accounts, matching the stated unseen-account stream. A random session split could leak account patterns and overstate generalization. Each fold fits preprocessing and selection independently; the final model refits on all 15,368 labelled sessions.

| Metric | Mean | Population std across folds |
|---|---:|---:|
| Precision | 0.3818 | 0.2986 |
| Recall | 0.6780 | 0.3402 |
| F1 | 0.4673 | 0.3445 |
| ROC-AUC | 0.9316 | 0.0805 |
| Average precision | 0.5888 | 0.4326 |

Precision/recall/F1 use threshold 0.5; ranking metrics use continuous scores. “PR-AUC” in metadata means sklearn average precision. With about 4.2% positives, average precision is more informative than accuracy alone. Fold std is not a confidence interval.

**Least confidence:** generalization to new account populations. Label concentration creates different fold prevalences and high metric variation; AP 0.5888 is a rough baseline expectation, not a performance promise. Synthetic data and no temporal holdout leave generator effects and future drift unmeasured. UA aliases, sensor aggregation and the noise rule add uncertainty. More tuning cannot establish real-world validity. The unlabelled stream supports correctness/latency checks, not a fresh quality estimate.

Optional training: `make train`. Defaults are `DATA_PATH=data` (directory or CSV path), `MODEL_PATH=models`, `OUTPUT_PATH=output`; CLI options `--data-path`, `--model-path`, `--output-path`, `--seed` override defaults/environment. Reports include fold metrics, noise analysis, coefficients, training-sample predictions and timings; training examples are not independent evaluation.

## Scaling and production gaps

At 100x arrival volume (10,000 records/s relative to the demo rate), this single worker is not a capacity claim. Measure parsing/inference/write bottlenecks, then try bounded microbatches with a maximum waiting time. If durable buffering or horizontal scaling is needed, add a broker, partition consumers and define offset/output consistency. Backpressure on a replay file is cheap; a real non-pausable source needs durable retention and an overflow policy.

Production also needs supervision, monitoring/alerts for lag/rejects/drift, privacy controls for rejected payloads, bounded retries for transient infrastructure failures, idempotency/restart recovery, atomic model promotion/rollback, capacity benchmarks, temporal validation, and calibrated thresholds tied to error costs. Deterministic malformed data should be quarantined rather than retried indefinitely.

## Verification and submission

See [recorded verification](docs/verification.md) for executed environments, commands, counts and artifact hash. CI is configured for native Ubuntu/Windows and Docker; a configured workflow is not evidence of a remote run until pushed. Tests cover parsers, training isolation, malformed-record continuation, backpressure, writer/worker failures, model startup and graceful shutdown.

Submit the **public GitHub repository URL** above, with model/metadata, Makefile, source and README committed. Preserve the incremental history. Before submission, push the commits, make the repository public, and confirm the URL/artifact are accessible while signed out. A private repository or invitation does not meet the requirement.

# Suspicious session scoring

A logistic regression baseline with a bounded CSV replay pipeline. The fitted model and preprocessing are included; running the pipeline requires no retraining.

## How to run

### Docker (recommended)

Install Git, GNU Make and Docker Engine/Desktop with Compose and Linux containers. The first build needs internet access. [Setup instructions](docs/setup.md) include installation commands and manual steps, including Docker Desktop initialization and any required restart. Complete those first.

Run these commands in order:

```sh
git clone https://github.com/lamnmh05/ml-intern-assignment.git
cd ml-intern-assignment
docker info
docker compose version
make docker-stream
```

The image uses **Python 3.11.15** and pinned dependencies from `requirements.txt`. It loads the committed model and replays the supplied file once, at up to 100 records/second. Expect progress every five seconds and, after roughly 45 seconds or longer:

```text
Run completed: read=4430 scored=4430 rejected=0 degraded=8; summary=...
```

Each run prints its directory under `output/stream/<UTC-time>-<run-id>/`:

| File | Contents |
|---|---|
| `scored_sessions.csv` | `source_row,session_id,risk_score,quality_flags` |
| `rejected_sessions.jsonl` | Rejected records and reasons; empty for the supplied stream |
| `summary.json` | Status, counters, throughput, queue high-water mark and model SHA-256 |

Run the acceptance check and tests:

```sh
make docker-verify
make docker-test
```

The verifier checks all 4,430 IDs in order, scores in `[0,1]`, eight degraded records, zero rejects, batch-inference parity and an unchanged artifact hash. Stream labels are unavailable, so this checks pipeline correctness only.

### Native alternative

After cloning, with Git, Make and **Python 3.11** (`venv`/pip) installed:

```sh
make install PYTHON=python3.11
make stream
make verify-stream
make test
```

On Windows PowerShell, replace the first command with `make install PYTHON="py -3.11"`. Installation creates `.venv`; activation is unnecessary. The artifact was built with Python 3.11.15; Windows CI uses 3.11.9 with the same dependency pins. See the [verification record](docs/verification.md).

### Configuration

Run from the repository root. CLI options override environment variables, then defaults:

| CLI option | Environment variable | Default |
|---|---|---|
| `--input` | `STREAM_INPUT` | `data/stream_sessions.csv` |
| `--model` | `STREAM_MODEL` | `models/suspicious_sessions.joblib` |
| `--output-dir` | `STREAM_OUTPUT_DIR` | `output/stream` |
| `--rate` | `STREAM_RATE` | `100`; `0` disables pacing |
| `--queue-size` | `STREAM_QUEUE_SIZE` | `128`; must be positive |

For example: `docker compose run --rm -e STREAM_RATE=0 -e STREAM_QUEUE_SIZE=16 stream`. Custom host inputs need an explicit mount, such as `--volume ./custom.csv:/app/custom.csv:ro -e STREAM_INPUT=custom.csv`. Keep container outputs under `/app/output` to retain them on the host.

## The model

Logistic regression (`class_weight='balanced'`, `max_iter=1000`, seed 42) provides an inspectable baseline while leaving time for reproducible serving. No model search or threshold tuning was performed.

| Raw columns | Processing and reason |
|---|---|
| `event_ts` | Five UTC calendar/epoch-day features capture activity patterns and collection drift. |
| `sensor_payload` | Ten coverage and variability summaries capture missing or inconsistent sensors; normalize aliases and convert variance to standard deviation. |
| `granted_permissions` | Nine counts/flags describe privilege combinations. |
| `client_ua` | Four normalized version/channel/OS features reduce inconsistent strings; unknown components become `-1`. |
| Other columns | Retain 12 numeric features; one-hot encode three categorical columns into 10 features. Exclude IDs and label. |

Numeric features use mean imputation and standardization; entirely missing features are retained as zero. Categories use mode imputation and fixed-vocabulary encoding. All learned preprocessing is fitted within each training fold and saved with the classifier.

The final model has **51 features**, including `noise_a`. Noise columns are removed only when both absolute Pearson correlation and permutation importance (average-precision decrease) are below 0.01. Selection uses a grouped holdout inside each outer training fold, keeping outer validation labels untouched. This removes `noise_b` and `noise_c`; `noise_a` remains despite negative permutation importance, an uncertainty in the chosen rule.

### Evaluation and uncertainty

**Five-fold GroupKFold by account** tests generalization to new accounts, matching the supplied stream. Random session splits could leak account patterns. The final artifact is refitted on all 15,368 labelled sessions after evaluation.

| Metric | Mean | Std across folds |
|---|---:|---:|
| Precision | 0.3818 | 0.2986 |
| Recall | 0.6780 | 0.3402 |
| F1 | 0.4673 | 0.3445 |
| ROC-AUC | 0.9316 | 0.0805 |
| Average precision | 0.5888 | 0.4326 |

Precision/recall/F1 use threshold 0.5. Average precision (`pr_auc` in metadata) summarizes ranking performance for the rare positive class (~4.2%), which accuracy alone would obscure. Fold standard deviations are not confidence intervals.

**Expected unseen performance:** AP around 0.59 is a rough baseline for similar new accounts, with substantial uncertainty. **Least confidence:** generalization across account populations, given the large fold variation. Synthetic data, heuristic parsing and the absence of temporal validation leave real-world performance and drift unmeasured. Scores are risk rankings; probability calibration has not been validated.

## The pipeline

```text
Training CSV -> grouped evaluation -> full-data refit -> joblib + metadata
                                                           |
                                                    load once at startup
                                                           |
Stream CSV -> paced producer -> bounded FIFO -> scoring consumer
                                                           |
                                        scored CSV + rejected JSONL + summary
```

**Why this design:** an in-memory queue and one consumer keep installation simple, preserve source order and provide bounded buffering with backpressure. This suits a finite, pausable CSV replay. The trade-offs are a single scoring bottleneck, no durable queue or checkpoint, and replay from the beginning after a crash. Per-record writes favor immediate visibility over throughput.

**Artifact lifecycle:** after native installation, optional `make train` evaluates and refits, replacing `models/suspicious_sessions.joblib` and its metadata. Commit both together. Docker copies them plus the custom transformers in `src.training`; serving loads the complete preprocessing/classifier pipeline once. Rebuild the image or restart the native worker after a model update. Every run records its model hash. Only load trusted joblib files.

### Failure behavior

| Condition | Behavior |
|---|---|
| Bad numeric, missing timestamp or unusable sensor/permission payload | Flag and score using saved parser fallbacks/imputation. Expected missing battery/consistency values are not flagged. |
| Unknown UA component | Use `-1` and add a quality flag. |
| Unseen categorical value | Encode as all zeros for that category group, without a dedicated quality flag. Empty categories use learned mode imputation. |
| Wrong field count, missing session ID or data-related inference failure | Write the record and reason to rejected JSONL; continue. |
| Model missing, corrupt or incompatible | Fail before ingestion/output creation; validate versions, positive class and startup inference. |
| Consumer falls behind | Full queue blocks the producer; no records are dropped to maintain rate. |
| Invalid header, unreadable input, broken CSV framing or writer failure | Exit nonzero; attempt a failed summary if an output directory exists. |
| Ctrl+C / SIGTERM | Stop ingestion, drain accepted records, close files and exit 130/143. |
| Abrupt crash | In-memory records are lost; restart creates a new run and replays the file. Flushing is not a durability guarantee. |

For completed/interrupted runs, `read = scored + rejected`; `degraded` counts scored records with flags. The eight malformed supplied records remain scoreable, although imputation may hide genuine risk.

### More time, 100x volume and production

With more time, prioritize restart recovery, lag/latency measurements and temporal validation.

**Proposed 100x solution**

```text
Session producers -> Kafka: sessions.raw (key = account_id)
                              |
                   Python scoring consumer group
                   bounded batches + saved model
                              |
                 Kafka: sessions.scored / sessions.rejected
```

| Technology | Why use it here? |
|---|---|
| Apache Kafka | Durable buffering, replay and partitioned consumer groups let ingestion continue while workers recover or scale. Keying by account preserves order within each account, rather than global file order. |
| Python 3.11 + `confluent-kafka` + existing scikit-learn artifact | Reuse tested preprocessing/model code; score batches instead of building a DataFrame and calling inference for every record. |
| Docker workers on Kubernetes | Package the pinned model/runtime together; restart failed workers and adjust the number of independent consumer processes. |
| Prometheus + Grafana | Track consumer lag, end-to-end p95 latency, throughput and rejection rate to guide scaling and detect overload. |

Start load testing with 12 input partitions, six worker replicas and batches capped at 256 records or 20 ms of collection time, whichever comes first. These are tuning candidates, not a capacity guarantee or latency bound. Size workers from measured sustained throughput, allow spare capacity, and test skewed account traffic and worker failure. Within this consumer group, useful parallelism is limited by the partition count. [Kafka consumer groups](https://kafka.apache.org/44/javadoc/org/apache/kafka/clients/consumer/KafkaConsumer.html) and [scikit-learn bulk prediction](https://scikit-learn.org/stable/computing/computational_performance.html) explain the mechanisms.

Publish scores/rejects and commit processed input offsets in the same Kafka transaction; disable auto-commit and have downstream consumers use `read_committed`. This makes recovery consistent within Kafka; external database/file sinks still need idempotent writes, keyed by event ID and model version. See the [Python transaction API](https://docs.confluent.io/platform/current/clients/confluent-kafka-python/html/index.html). Set retention from the required outage window and measured bytes/second, provision replicated storage, and reject ingestion explicitly when durable capacity is exhausted. The trade-off is extra infrastructure, operational cost and batch waiting time; capacity must be validated at 10,000 records/s before rollout.

Production additionally needs supervision, lag/reject/drift alerts, privacy controls for rejected payloads, bounded transient retries, idempotent outputs, atomic model promotion/rollback and calibrated decision thresholds tied to error costs.

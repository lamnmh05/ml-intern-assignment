# Verification record

Recorded runs: **2026-12-05 (Asia/Ho_Chi_Minh)**, using a fresh local clone at implementation revision `3845533`. This is historical verification of that revision; documentation edits do not constitute a new test run. Output-directory timestamps are UTC.

## Artifact and acceptance checks

The supplied model was preserved without full-data retraining for Parts 2–4. Tests fit small temporary fixtures.

```text
models/suspicious_sessions.joblib
SHA-256: 931ea1bf5fbc1ca5e91f9dab822b3da1f955969edad7ef3870f1053fb3afd604
```

The [acceptance verifier](../src/streaming/verify.py) checks source order, all session IDs, unique IDs, finite scores in `[0,1]`, batch-inference parity (`atol=1e-12`, `rtol=1e-10`) and an unchanged artifact hash. The supplied stream completed with:

```text
read=4430 scored=4430 rejected=0 degraded=8 status=completed
```

The eight degraded records were scored with these flags (`source_row` excludes the header):

| Source row | Session ID | Quality flag |
|---:|---|---|
| 670 | h_001175 | `unusable:event_ts` |
| 1297 | h_003290 | `unusable:sensor_payload` |
| 1823 | h_002317 | `invalid_numeric:handshake_ms` |
| 2018 | h_001300 | `invalid_numeric:handshake_ms` |
| 2282 | h_000748 | `unusable:sensor_payload` |
| 2457 | h_000386 | `invalid_numeric:retry_count` |
| 2977 | h_003196 | `invalid_numeric:retry_count` |
| 3478 | h_004034 | `unusable:event_ts` |

## Fresh-clone results

The clone contained committed source, data and artifacts; no virtualenv, output or project cache was copied. Dependency installation used the internet.

| Environment | Command | Recorded result |
|---|---|---|
| Windows x86-64, Python 3.11.15, GNU Make | `make install PYTHON=<installed Python 3.11 executable>` | Fresh virtualenv, pinned dependencies and `pip check` passed |
| Same native environment | `make stream` | 4,430 scored, 8 degraded, 0 rejected; 73.64 s with default pacing |
| Same native environment | `make verify-stream` | Acceptance checks and batch parity passed; hash unchanged |
| Same native environment | `make test` | 135 passed, 1 skipped; 87% aggregate coverage |
| Docker Linux/x86-64, Python 3.11.15 | `make docker-stream` | Image build and `pip check` passed; 4,430 scored, 8 degraded, 0 rejected; 49.76 s |
| Same container environment | `make docker-test` | 136 passed, no skips; 88% aggregate coverage |
| Same container environment | `make docker-verify` | Acceptance checks and batch parity passed; hash unchanged; 54.56 s unpaced |

The install used a workstation-specific executable through `PYTHON`; no absolute path was added to repository configuration. For a new Windows checkout, use the README's `make install PYTHON="py -3.11"`.

The Windows skip is the POSIX subprocess SIGINT test; event-based draining is tested on Windows, and subprocess SIGINT passes in Linux. Docker ran on the same physical Windows workstation (Engine 29.10.1 / Compose 5.8.1), providing a clean Linux container rather than a second machine.

Some checks ran concurrently. Timings cover replay/scoring/output, excluding model startup, installation and verifier batch comparison; they are observations, not controlled capacity benchmarks. The [CI workflow](../.github/workflows/verify.yml) configures Ubuntu Python 3.11.15, Windows Python 3.11.9 and Docker checks; configuration alone is not evidence of a successful CI run.

## Reproducibility and limits

An initial container build failed `pip check`: a preinstalled `wheel` required newer `packaging` than the project's pin. The final [Dockerfile](../Dockerfile) installs into an isolated virtualenv, preserving the model's dependencies. The Python image is pinned by version and digest.

These checks establish engineering correctness on the supplied stream, whose labels are unavailable. They do not establish unseen prediction quality or production readiness. The README's Kafka/worker architecture and 10,000-record/s target are proposals, not implemented or benchmarked results. To repeat the checks, follow the [README](../README.md#how-to-run).

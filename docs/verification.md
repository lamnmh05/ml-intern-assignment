# Verification record

Executed on **2026-12-05 (Asia/Ho_Chi_Minh)**. Run directory timestamps are UTC and can therefore show the preceding date.

## Artifact and dataset

The Part 1 model and metadata were preserved; no full-data retraining or hyperparameter changes were performed for Parts 2–4. Tests train only small temporary fixtures.

```text
models/suspicious_sessions.joblib
SHA-256: 931ea1bf5fbc1ca5e91f9dab822b3da1f955969edad7ef3870f1053fb3afd604
```

The acceptance verifier checks every ID/source ordinal, no duplicate IDs, all scores finite and in `[0,1]`, and per-record predictions against independent full-batch inference (`atol=1e-12`, `rtol=1e-10`). It rechecks the model hash after inference.

Expected supplied-stream results:

```text
read=4430 scored=4430 rejected=0 degraded=8 status=completed
```

| Source record | Session | Quality flag |
|---:|---|---|
| 670 | h_001175 | unusable:event_ts |
| 1297 | h_003290 | unusable:sensor_payload |
| 1823 | h_002317 | invalid_numeric:handshake_ms |
| 2018 | h_001300 | invalid_numeric:handshake_ms |
| 2282 | h_000748 | unusable:sensor_payload |
| 2457 | h_000386 | invalid_numeric:retry_count |
| 2977 | h_003196 | invalid_numeric:retry_count |
| 3478 | h_004034 | unusable:event_ts |

Example scored output (last floating-point digits can vary across environments):

```csv
source_row,session_id,risk_score,quality_flags
1,h_001935,0.14131880073650793,
2,h_001243,0.5214048063033568,
```

## Initial Windows checks

Windows x86-64 / Python 3.11.15, from the development checkout:

- `python -m pytest tests/ -q --cov=src --cov-report=term-missing`: **135 passed, 1 skipped**, 87% aggregate coverage. The skipped test sends POSIX SIGINT to a subprocess; event-based shutdown/draining is exercised on Windows.
- `python -m src.streaming.verify --output-dir output/verification`: passed all acceptance checks; replay elapsed approximately **45.16 seconds**, **98.10 scored records/s** with pacing disabled.
- `docker compose config --quiet`: passed.

Timing includes replay/scoring/output and excludes model startup, dependency installation and the verifier's batch comparison. It is an observation on this workstation, not a production capacity benchmark. Coverage includes standalone CLI/verification modules exercised separately from the pytest coverage run.

## Fresh local clone

A separate local Git clone at implementation revision `3845533` was created without copying a virtualenv, output, project cache or untracked source files. The clone obtained committed source/data/artifacts from Git; dependency installation used the internet. The following Make targets were executed from that clone:

| Environment | Command | Result |
|---|---|---|
| Windows x86-64, Python 3.11.15, GNU Make | `make install PYTHON=<installed Python 3.11 executable>` | Fresh virtualenv, pinned install and `pip check` passed |
| Same native environment | `make stream` | Completed: 4,430 scored, 8 degraded, 0 rejected; 73.64 s at default pacing |
| Same native environment | `make verify-stream` | All acceptance assertions and batch parity passed; artifact hash unchanged |
| Same native environment | `make test` | 135 passed, 1 POSIX-only skip; 87% aggregate coverage |
| Docker Desktop Linux/x86-64, Python 3.11.15 | `make docker-stream` | Clean image dependency installation and `pip check` passed; 4,430 scored, 8 degraded, 0 rejected; replay 49.76 s |
| Same container environment | `make docker-test` | **136 passed**, no skips, 88% aggregate coverage, including subprocess SIGINT shutdown |
| Same container environment | `make docker-verify` | All 4,430 per-record scores matched batch inference; 8 degraded, 0 rejected, unchanged artifact SHA-256; unpaced replay 54.56 s |

The native installation explicitly selected the workstation's Python 3.11 executable through the documented `PYTHON` override; no absolute workstation path was added to repository configuration. Some checks ran concurrently, so timings are affected by shared CPU/disk load and should not be compared as controlled benchmarks.

The Docker host used Engine 29.10.1 / Compose 5.8.1. Build logs confirmed the runtime image digest in the Dockerfile, `/opt/venv/bin/python` for tests, and `No broken requirements found`. This is a clean Linux container on the same physical Windows workstation, not a second physical machine.

## Reproducibility issue caught during verification

The first container build installed dependencies into the image's global Python. `pip check` caught the base image's preinstalled `wheel 0.46.3` requiring `packaging>=24`, while the assignment environment pins `packaging==23.2`. The build correctly failed rather than continuing with inconsistent dependencies.

The final Dockerfile creates an isolated virtualenv before installation; native CI also creates a virtualenv. This preserves the artifact's dependency pins without inheriting unrelated base/runner packages. The Python image is pinned by version and multi-platform digest. Pip's download cache is a BuildKit cache mount and does not become part of the image.

## CI and limits

The first [GitHub Actions run](https://github.com/lamnmh05/ml-intern-assignment/actions/runs/47412625335) passed the native Ubuntu and Docker jobs. The Windows job failed before tests, in `actions/setup-python`, because version `3.11.15` is not available for Windows in the action's distribution catalog. The earlier local Windows 3.11.15 checks used a separately installed interpreter and therefore did not exercise this CI bootstrap step.

The workflow now pins runtime versions per platform: Ubuntu 3.11.15 and Windows 3.11.9. Both entries were checked against the official [actions/python-versions manifest](https://raw.githubusercontent.com/actions/python-versions/main/versions-manifest.json), including a Windows x64 download for 3.11.9. Docker remains pinned to 3.11.15. Library pins and model bytes are unchanged; the supported runtime contract remains Python 3.11.

Follow-up checks used portable CPython **3.11.9 on Windows x64** with a newly created virtualenv and the existing pinned requirements. The official action distribution archive was also downloaded to verify its availability; the local application checks used the portable interpreter, not the GitHub-hosted bootstrap action itself.

- Runtime guard, dependency installation and `pip check`: passed.
- `python -m pytest tests/ -q --cov=src --cov-report=term-missing`: **135 passed, 1 POSIX-only skip**, 87% aggregate coverage, 33.64 s.
- `python -m src.streaming.verify --output-dir output/ci-fix-win3119`: **4,430 scored, 8 degraded, 0 rejected**; batch parity and unchanged artifact hash verified.

OS prerequisite installers were not executed; `setup.md` documents those steps separately. No second physical machine or macOS test is claimed. The corrected workflow needs a new remote run after the fix is pushed; success of that run is not assumed from local checks.

## Dataset directory migration

Implementation revision `439fef8` moves the two input CSVs into `data/`. Earlier sections above record checks against earlier revisions and retain their original context. The migration changes only file locations and default input paths, not data, learned features, dependency pins or the fitted artifact.

Hashes before/after the move and in a fresh local Windows clone matched:

| File | SHA-256 |
|---|---|
| `data/sessions_train.csv` | `2cb1b464d706010b75d61e134142b4140bd9797a2f221c13231a9257a070d853` |
| `data/stream_sessions.csv` | `3174f7b50fad612fbb3a52da7bb48f5746154d9fd6e123631cda5b2e6f221483` |
| `models/suspicious_sessions.joblib` | `931ea1bf5fbc1ca5e91f9dab822b3da1f955969edad7ef3870f1053fb3afd604` |
| `models/suspicious_sessions.metadata.json` | `90c1a0299fe8c5ff80e4fd3ad71ae3031d76ac8e66e7a5a9887a8bff46648358` |

A separate clone of that revision contains neither CSV at its root. Native checks used the existing pinned Windows Python 3.11.9 virtualenv selected via Make's `VENV_PYTHON` override; source, data and model were read from the new clone. Docker built from the same clone, copying the CSVs into `/app/data/`.

- Default `load_training_data()` loaded **15,368 rows / 25 columns** on native and Docker. The native result matched an explicit `data/sessions_train.csv` override. Both the clone and container had no CSV copies at their roots. No full-data retraining was performed.
- `make test`: **135 passed, 1 POSIX-only skip**, on Windows Python 3.11.9.
- `make docker-test`: **136 passed**, including the subprocess SIGINT test, on Linux Python 3.11.15.
- `make docker-verify`: default `data/stream_sessions.csv` produced **4,430 scored, 8 degraded, 0 rejected**, with source-order/batch parity and an unchanged model hash.
- `make verify-stream` on Windows Python 3.11.9 passed the same checks using the default `data/stream_sessions.csv`; its summary recorded that new path and exit code 0.
- Existing tests using temporary CSV paths and CLI/environment overrides passed. A tracked-file search found no remaining runtime dependency on either CSV at the repository root; the loader's filename suffix, temporary fixtures and original assignment text remain intentional.

Makefile commands and CI runtime versions remain unchanged. Explicit overrides still take precedence: an existing `DATA_PATH=.` or `STREAM_INPUT=stream_sessions.csv` must be updated or unset; there is no fallback to root copies.

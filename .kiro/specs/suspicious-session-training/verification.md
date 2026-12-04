# Verification evidence

Completed on 2026-12-05 (Asia/Saigon), Windows, Python 3.11.15 and GNU Make 4.4.1.

## Clean-copy checks

Created a separate source/data copy in the ignored .verification/checkout directory with no virtualenv. Used the exact Makefile targets with an explicit Python 3.11 interpreter for install. The Windows sandbox required approval for package downloads and temporary-file/Git writes; TEMP/TMP were set to a directory inside the workspace for the clean-copy tests.

| Check | Result |
|---|---|
| make install | Passed: new virtualenv, pinned dependencies and pip check |
| make train | Passed: all 15,368 rows, 646 positives, five account-grouped folds |
| make test | Passed: 103 tests, 96% coverage, no warnings |
| make clean | Passed: empty output; project caches removed |
| Cleanup preservation | SHA256 unchanged for model, source CSV and virtualenv Python |
| Reproducibility | Exact prediction equality for 200 rows and identical fold summary metrics across two training runs |
| Artifact | Joblib roundtrip, valid metadata, 51 features, below 100 MB |
| Input integrity | Original CSV files unchanged |

Tests include 100-example Hypothesis properties, UTC calendar boundaries, malformed inputs, all-missing feature branches, unseen/empty categorical values, binary probability outputs, validation failures, CLI override/error handling and a spy checking that outer validation accounts never enter noise selection. Fitted preprocessing is tested through pipeline[:-1].transform(X).

## Measured results

- precision: 0.381838 +/- 0.298581
- recall: 0.678000 +/- 0.340169
- f1: 0.467286 +/- 0.344523
- roc_auc: 0.931620 +/- 0.080457
- pr_auc: 0.588774 +/- 0.432580

Final exclusions: noise_b, noise_c. The correlation rule retains noise_a despite slightly negative holdout importance; this is documented rather than tuned away.

Measured training/report preparation: 143.39 s; batch scoring 15,368 rows: 12.16 s; single-record mean/p95 over 100 rows: 8.15/10.92 ms. Hardware load affects these timings. Total training command was approximately 156 s, under the five-minute requirement.

Validation positives by fold: 223, 7, 307, 88, 21. Large fold variation limits claims about new account populations. These measurements are from synthetic data, not production.

Training metadata source HEAD: b67234030ca4e7abe02ea88154511b593232ab52. Source, tests, artifact, documentation and checklist are committed locally in separate logical commits; no push is performed. Kiro tasks.meta.json is preserved without invented execution-history records.

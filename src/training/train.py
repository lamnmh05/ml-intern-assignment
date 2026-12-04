"""Reproducible, account-grouped training: python -m src.training.train."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import random
import subprocess
import time
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.inspection import permutation_importance
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from .data_loading import load_training_data
from .pipeline_builder import build_pipeline, NOISE


def save_json(path, value):
    """Write readable strict JSON."""
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def require_classes(y, context):
    if len(np.unique(y)) != 2:
        raise ValueError(f'{context} must contain both classes; account distribution is unsuitable')


def analyze_noise_columns(X, y, seed=42, output_path=None):
    """Use a grouped holdout inside the supplied training partition only.

    Importance is the absolute decrease in average precision, not a percent
    normalized across features. Negative importance also meets the < .01 rule.
    """
    split = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=seed)
    train, valid = next(split.split(X, y, groups=X.account_id))
    require_classes(y.iloc[train], 'Noise training split')
    require_classes(y.iloc[valid], 'Noise validation split')
    model = build_pipeline([], seed).fit(X.iloc[train], y.iloc[train])
    # Only permute the three candidate noise columns; identical preprocessing
    # and predictions to raw-column permutation, without reparsing all rows.
    transformed = model[:-1].transform(X.iloc[valid])
    names = model[:-1].get_feature_names_out().tolist()
    positions = [names.index('numeric__' + c) for c in NOISE]
    class CandidateScorer:
        def fit(self, X, y=None):
            return self

        def score(self, candidates, labels):
            values = transformed.copy()
            values[:, positions] = candidates
            return average_precision_score(labels, model[-1].predict_proba(values)[:, 1])
    importance = permutation_importance(CandidateScorer(), transformed[:, positions],
                                        y.iloc[valid], n_repeats=5, random_state=seed)
    evidence = {}
    excluded = []
    for i, col in enumerate(NOISE):
        correlation = X[col].corr(y)
        correlation = float(correlation) if np.isfinite(correlation) else 0.0
        drop = abs(correlation) < .01 and importance.importances_mean[i] < .01
        evidence[col] = dict(correlation=correlation,
                             importance=float(importance.importances_mean[i]),
                             importance_std=float(importance.importances_std[i]), excluded=bool(drop))
        if drop:
            excluded.append(col)
    logging.info('Noise analysis: %s', evidence)
    if output_path:
        save_json(Path(output_path) / 'noise_analysis.json', evidence)
    return excluded


def evaluate(y, scores):
    predicted = scores >= .5
    return dict(precision=float(precision_score(y, predicted, zero_division=0)),
                recall=float(recall_score(y, predicted, zero_division=0)),
                f1=float(f1_score(y, predicted, zero_division=0)),
                roc_auc=float(roc_auc_score(y, scores)),
                pr_auc=float(average_precision_score(y, scores)))


@threadpool_limits.wrap(limits=1)
def train(data_path='data', model_path='models', output_path='output', seed=42):
    """Evaluate untouched accounts, refit, and serialize the complete pipeline."""
    started = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    model_path, output_path = Path(model_path), Path(output_path)
    model_path.mkdir(parents=True, exist_ok=True)
    output_path.mkdir(parents=True, exist_ok=True)
    versions = {p: importlib.metadata.version(p) for p in
                ['pandas', 'numpy', 'scikit-learn', 'joblib', 'hypothesis']}
    logging.info('Python=%s libraries=%s seed=%s', platform.python_version(), versions, seed)
    data = load_training_data(data_path)
    X, y = data.drop(columns='label'), data.label
    folds = []
    fold_details = []
    for fold, (tr, va) in enumerate(GroupKFold(5).split(X, y, X.account_id), 1):
        require_classes(y.iloc[tr], f'Fold {fold} training')
        require_classes(y.iloc[va], f'Fold {fold} validation')
        excluded = analyze_noise_columns(X.iloc[tr], y.iloc[tr], seed)
        model = build_pipeline(excluded, seed).fit(X.iloc[tr], y.iloc[tr])
        metrics = evaluate(y.iloc[va], model.predict_proba(X.iloc[va])[:, 1])
        folds.append(metrics)
        details = dict(fold=fold, training_samples=len(tr), validation_samples=len(va),
                       training_positive_samples=int(y.iloc[tr].sum()),
                       validation_positive_samples=int(y.iloc[va].sum()), features_excluded=excluded)
        fold_details.append(details)
        logging.info('Fold %d/5 metrics=%s details=%s', fold, metrics, details)
    summary = {k: dict(mean=float(np.mean([f[k] for f in folds])),
                       std=float(np.std([f[k] for f in folds]))) for k in folds[0]}
    save_json(output_path / 'metrics.json', dict(folds=folds, fold_details=fold_details, summary=summary))
    excluded = analyze_noise_columns(X, y, seed, output_path)
    model = build_pipeline(excluded, seed).fit(X, y)
    artifact = model_path / 'suspicious_sessions.joblib'
    joblib.dump(model, artifact)
    size = artifact.stat().st_size / 1024 ** 2
    if size >= 100:
        raise ValueError(f'Artifact exceeds 100 MB: {size:.2f}')
    names = model[:-1].get_feature_names_out().tolist()
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    metadata = dict(model_name='suspicious_sessions', training_date=datetime.now(timezone.utc).isoformat(),
                    python_version=platform.python_version(), library_versions=versions,
                    random_seed=seed, training_samples=len(y), positive_samples=int(y.sum()),
                    negative_samples=int((y == 0).sum()), cv_strategy='GroupKFold', cv_splits=5,
                    cv_groups_key='account_id', evaluation_metrics=summary,
                    pr_auc_definition='average_precision_score', classification_threshold=.5,
                    pipeline_steps=list(model.named_steps), features_included=names,
                    feature_count=len(names), features_excluded=excluded, artifact_size_mb=size,
                    training_script='src/training/train.py', git_commit=commit)
    save_json(model_path / 'suspicious_sessions.metadata.json', metadata)
    ranking = sorted([dict(feature=n, coefficient=float(c)) for n, c in
                      zip(names, model[-1].coef_[0])], key=lambda r: abs(r['coefficient']), reverse=True)
    save_json(output_path / 'feature_importance.json', ranking)
    scores = model.predict_proba(X)[:, 1]
    report = data[['session_id', 'label']].rename(columns={'label': 'actual_label'}).copy()
    report['predicted_label'] = (scores >= .5).astype(int)
    report['risk_score'] = scores
    correct = report.actual_label == report.predicted_label
    import pandas as pd
    pd.concat([report[correct].head(10), report[~correct].head(10)]).to_csv(
        output_path / 'sample_predictions.csv', index=False)
    batch_started = time.perf_counter()
    model.predict_proba(X)
    batch_seconds = time.perf_counter() - batch_started
    single_times = []
    for i in range(min(100, len(X))):
        tick = time.perf_counter()
        model.predict_proba(X.iloc[[i]])
        single_times.append(time.perf_counter() - tick)
    save_json(output_path / 'performance_report.json',
              dict(training_seconds=batch_started - started, batch_rows=len(X),
                   batch_seconds=batch_seconds, single_rows=len(single_times),
                   single_mean_ms=float(np.mean(single_times) * 1000),
                   single_p95_ms=float(np.percentile(single_times, 95) * 1000)))
    logging.info('Evaluation=%s; artifact=%s size=%.3f MB features=%d', summary, artifact, size, len(names))
    return model, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-path', default=os.getenv('DATA_PATH', 'data'))
    parser.add_argument('--model-path', default=os.getenv('MODEL_PATH', 'models'))
    parser.add_argument('--output-path', default=os.getenv('OUTPUT_PATH', 'output'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    Path(args.output_path).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(
                            Path(args.output_path) / 'training.log', encoding='utf-8')], force=True)
    try:
        train(**vars(args))
    except Exception:
        logging.exception('Training failed')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

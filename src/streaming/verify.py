"""Acceptance check against the supplied unlabelled stream, without retraining."""
import hashlib
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.training.pipeline_builder import CATEGORICAL, NOISE, NUMERIC
from .__main__ import parse_args
from .runner import run


def verify(input_path='data/stream_sessions.csv', model_path='models/suspicious_sessions.joblib',
           output_dir='output/verification'):
    before = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
    directory, summary = run(input_path, model_path, output_dir, rate=0)
    assert summary['status'] == 'completed', summary
    assert (summary['read'], summary['scored'], summary['degraded'], summary['rejected']) == (4430, 4430, 8, 0), summary
    scores = pd.read_csv(directory / 'scored_sessions.csv', keep_default_na=False)
    reference = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    assert scores.session_id.tolist() == reference.session_id.tolist()
    np.testing.assert_array_equal(scores.source_row, np.arange(1, len(reference) + 1))
    assert scores.session_id.is_unique
    assert np.isfinite(scores.risk_score).all()
    assert scores.risk_score.between(0, 1).all()
    # Independent batch conversion provides an oracle for per-record inference.
    for column in NUMERIC + NOISE:
        reference[column] = pd.to_numeric(reference[column], errors='coerce').replace(
            [np.inf, -np.inf], np.nan)
    for column in CATEGORICAL:
        reference[column] = reference[column].replace('', np.nan)
    model = joblib.load(model_path)
    positive_index = list(model.classes_).index(1)
    expected = model.predict_proba(reference)[:, positive_index]
    np.testing.assert_allclose(scores.risk_score, expected, atol=1e-12, rtol=1e-10)
    assert before == hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
    assert summary['model_sha256'] == before
    assert (directory / 'rejected_sessions.jsonl').read_text(encoding='utf-8') == ''
    logging.info('VERIFIED: 4430 scores, 8 degraded, 0 rejected; batch parity and artifact SHA-256 unchanged')
    return directory


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    args = parse_args(argv)
    try:
        verify(args.input, args.model, args.output_dir)
    except Exception:
        logging.exception('Stream verification failed')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

"""One producer, one scoring consumer, bounded memory and explicit failure boundaries."""
import csv
import hashlib
import importlib.metadata
import json
import logging
import math
from pathlib import Path
import platform
from queue import Empty, Full, Queue
import signal
import threading
import time
import uuid
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning

from .records import normalize_record, RecordError

LOGGER = logging.getLogger(__name__)


def load_model(path):
    """Validate the trusted artifact before starting ingestion or creating outputs."""
    path = Path(path)
    metadata_path = path.with_suffix('.metadata.json')
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        for package in ('numpy', 'pandas', 'scikit-learn', 'joblib'):
            expected = metadata['library_versions'][package]
            actual = importlib.metadata.version(package)
            if actual != expected:
                raise ValueError(f'{package} version mismatch: expected {expected}, got {actual}; '
                                 'install requirements.txt or use Docker')
    with warnings.catch_warnings():
        warnings.simplefilter('error', InconsistentVersionWarning)
        model = joblib.load(path)
    positive = np.flatnonzero(np.asarray(model.classes_) == 1)
    if len(positive) != 1:
        raise ValueError('Model must contain exactly one positive class labelled 1')
    columns = [column for _, transformer, branch in model.named_steps['features'].transformers_
               if transformer != 'drop' and isinstance(branch, list) for column in branch]
    # Use plausible types and exercise the complete serialized preprocessing graph.
    probe = {column: '0' for column in columns}
    probe.update(session_id='startup-probe', event_ts='2026-09-01T00:00:00Z',
                 sensor_payload='{"accel":{"mean":0,"std":1}}',
                 granted_permissions='camera', client_ua='GCApp/4.1.0 (os_a; build=stable)',
                 connection_type='wifi', os_family='os_a', app_build_channel='stable')
    normalized, _ = normalize_record(probe)
    score_record(model, int(positive[0]), normalized)
    return model, int(positive[0]), columns


def score_record(model, positive_index, record):
    score = float(model.predict_proba(pd.DataFrame([record]))[0, positive_index])
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise RecordError('Model returned a nonfinite or out-of-range score')
    return score


def _produce(reader, queue, stopped, done, failures, counters, rate):
    try:
        for source_row, raw in enumerate(reader, 1):
            if stopped.is_set():
                break
            while not stopped.is_set():
                try:
                    queue.put((source_row, raw), timeout=0.1)
                    counters['read'] += 1
                    counters['queue_high_water'] = max(counters['queue_high_water'], queue.qsize())
                    break
                except Full:
                    continue
            if rate and stopped.wait(1 / rate):
                break
    except Exception as exc:
        failures.append(exc)
    finally:
        done.set()


def _write_summary(directory, summary):
    temporary = directory / 'summary.json.tmp'
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(directory / 'summary.json')


def run(input_path='data/stream_sessions.csv', model_path='models/suspicious_sessions.joblib',
        output_dir='output/stream', rate=100.0, queue_size=128, stop_event=None):
    """Replay once. A supplied stop event supports graceful programmatic shutdown."""
    if not math.isfinite(rate) or rate < 0 or queue_size < 1:
        raise ValueError('rate must be finite and >= 0; queue-size must be >= 1')
    model, positive_index, columns = load_model(model_path)
    started = time.monotonic()
    stopped = stop_event if stop_event is not None else threading.Event()
    done = threading.Event()
    queue = Queue(maxsize=queue_size)
    failures = []
    summary = dict(status='running', read=0, scored=0, rejected=0, degraded=0,
                   queue_high_water=0, input=str(input_path), model=str(model_path),
                   model_sha256=hashlib.sha256(Path(model_path).read_bytes()).hexdigest(),
                   python_version=platform.python_version(), rate=rate, queue_size=queue_size)
    handlers = {}
    interrupted = []
    producer = None
    directory = None

    def interrupt(signum, frame):
        interrupted.append(signum)
        stopped.set()

    try:
        with Path(input_path).open(newline='', encoding='utf-8-sig') as source:
            reader = csv.DictReader(source, strict=True)
            header = reader.fieldnames
            if not header or len(set(header)) != len(header):
                raise ValueError('CSV header must be nonempty with unique column names')
            missing = set(columns + ['session_id']) - set(header)
            if missing:
                raise ValueError(f'Missing required columns: {sorted(missing)}')
            directory = Path(output_dir) / (time.strftime('%Y%m%dT%H%M%S', time.gmtime())
                                           + '-' + uuid.uuid4().hex[:12])
            directory.mkdir(parents=True)
            LOGGER.info('Run output: %s', directory)
            with (directory / 'scored_sessions.csv').open('w', newline='', encoding='utf-8') as scores, \
                    (directory / 'rejected_sessions.jsonl').open('w', encoding='utf-8') as rejects:
                writer = csv.DictWriter(scores, fieldnames=['source_row', 'session_id',
                                                            'risk_score', 'quality_flags'])
                writer.writeheader()
                scores.flush()
                if threading.current_thread() is threading.main_thread():
                    for signum in (signal.SIGINT, signal.SIGTERM):
                        handlers[signum] = signal.signal(signum, interrupt)
                producer = threading.Thread(target=_produce, name='csv-replay', args=(
                    reader, queue, stopped, done, failures, summary, rate))
                producer.start()
                next_progress = time.monotonic() + 5
                while True:
                    try:
                        source_row, raw = queue.get(timeout=0.1)
                    except Empty:
                        if done.is_set():
                            break
                    else:
                        try:
                            record, flags = normalize_record(raw)
                            risk_score = score_record(model, positive_index, record)
                        except (RecordError, ValueError, TypeError, OverflowError) as exc:
                            # Only the data/score boundary is recoverable. I/O below is fatal.
                            rejects.write(json.dumps(dict(source_row=source_row,
                                session_id=raw.get('session_id'), error_type=type(exc).__name__,
                                error_message=str(exc), raw_record=raw), allow_nan=False) + '\n')
                            rejects.flush()
                            summary['rejected'] += 1
                        else:
                            writer.writerow(dict(source_row=source_row, session_id=record['session_id'],
                                                 risk_score=risk_score, quality_flags=';'.join(flags)))
                            scores.flush()
                            summary['scored'] += 1
                            summary['degraded'] += bool(flags)
                    if time.monotonic() >= next_progress:
                        LOGGER.info('read=%s scored=%s rejected=%s degraded=%s queue~=%s',
                                    summary['read'], summary['scored'], summary['rejected'],
                                    summary['degraded'], queue.qsize())
                        next_progress = time.monotonic() + 5
                if failures:
                    raise RuntimeError(f'CSV producer failed: {failures[0]}') from failures[0]
                if summary['read'] and not summary['scored']:
                    raise RuntimeError('No records could be scored; inspect rejected output')
                if summary['read'] != summary['scored'] + summary['rejected']:
                    raise RuntimeError('Record accounting invariant failed')
                summary['status'] = 'interrupted' if stopped.is_set() else 'completed'
    except Exception as exc:
        summary.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        stopped.set()
        if producer is not None:
            producer.join()
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
        summary['elapsed_s'] = time.monotonic() - started
        summary['throughput_rps'] = summary['scored'] / max(summary['elapsed_s'], 1e-9)
        summary['exit_code'] = (128 + interrupted[0] if interrupted else
                                130 if summary['status'] == 'interrupted' else
                                1 if summary['status'] == 'failed' else 0)
        if directory is not None:
            _write_summary(directory, summary)
            LOGGER.info('Run %s: read=%s scored=%s rejected=%s degraded=%s; summary=%s',
                        summary['status'], summary['read'], summary['scored'], summary['rejected'],
                        summary['degraded'], directory / 'summary.json')
    return directory, summary

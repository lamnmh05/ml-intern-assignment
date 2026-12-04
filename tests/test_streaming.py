"""Serving contracts, recovery boundaries and shutdown without external services."""
import csv
import json
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import joblib
import numpy as np
import pandas as pd
import pytest

from src.streaming.__main__ import parse_args
from src.streaming.records import normalize_record, RecordError
from src.streaming import runner

MODEL = Path('models/suspicious_sessions.joblib')


@pytest.fixture
def raw():
    with open('data/stream_sessions.csv', newline='', encoding='utf-8') as source:
        return next(csv.DictReader(source))


def write_input(path, records, fieldnames=None):
    with path.open('w', newline='', encoding='utf-8') as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames or list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return path


def read_scores(directory):
    return pd.read_csv(directory / 'scored_sessions.csv', keep_default_na=False)


@pytest.mark.parametrize('value', ['N/A', '-', 'inf', '-inf', 'nan', '1e999', ''])
def test_invalid_numeric_is_imputed_and_flagged(raw, value):
    raw['handshake_ms'] = value
    normalized, flags = normalize_record(raw)
    assert np.isnan(normalized['handshake_ms'])
    assert flags == ['invalid_numeric:handshake_ms']


def test_expected_missing_and_unknown_categories(raw):
    raw.update(battery_level='', sensor_consistency='', connection_type='new-network')
    normalized, flags = normalize_record(raw)
    assert np.isnan(normalized['battery_level'])
    assert np.isnan(normalized['sensor_consistency'])
    assert not flags
    raw['connection_type'] = ''
    assert np.isnan(normalize_record(raw)[0]['connection_type'])


@pytest.mark.parametrize('column,value,flag', [
    ('event_ts', '', 'unusable:event_ts'),
    ('sensor_payload', '{"truncated":', 'unusable:sensor_payload'),
    ('granted_permissions', '', 'unusable:granted_permissions'),
    ('client_ua', 'unknown', 'unknown:client_ua'),
])
def test_parser_quality_flags(raw, column, value, flag):
    raw[column] = value
    assert flag in normalize_record(raw)[1]


def test_reject_missing_identity_and_wrong_width(raw):
    with pytest.raises(RecordError, match='field count'):
        normalize_record(dict(raw, event_ts=None))
    with pytest.raises(RecordError, match='field count'):
        normalize_record({**raw, None: ['unexpected']})
    raw['session_id'] = ' '
    with pytest.raises(RecordError, match='session_id'):
        normalize_record(raw)


def test_valid_invalid_valid_and_separate_runs(raw, tmp_path):
    invalid = dict(raw, session_id='')
    source = write_input(tmp_path / 'input.csv', [raw, invalid, dict(raw, session_id='last')])
    first, summary = runner.run(source, output_dir=tmp_path / 'runs', rate=0, queue_size=1)
    second, _ = runner.run(source, output_dir=tmp_path / 'runs', rate=0)
    assert first != second
    assert (summary['read'], summary['scored'], summary['rejected']) == (3, 2, 1)
    assert read_scores(first).session_id.tolist() == [raw['session_id'], 'last']
    rejection = json.loads((first / 'rejected_sessions.jsonl').read_text())
    assert rejection['source_row'] == 2
    assert rejection['raw_record'] == invalid
    assert json.loads((first / 'summary.json').read_text()) == summary


def test_csv_width_errors_do_not_stop_next_record(raw, tmp_path):
    source = write_input(tmp_path / 'input.csv', [raw])
    with source.open('a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(list(raw.values()) + ['extra'])
        writer.writerow(list(raw.values())[:-1])
        writer.writerow(list(raw.values()))
    directory, summary = runner.run(source, output_dir=tmp_path / 'runs', rate=0)
    assert (summary['read'], summary['scored'], summary['rejected']) == (4, 2, 2)
    assert read_scores(directory).source_row.tolist() == [1, 4]


def test_slow_consumer_backpressure_preserves_order(raw, tmp_path, monkeypatch):
    source = write_input(tmp_path / 'input.csv', [dict(raw, session_id=str(i)) for i in range(12)])
    original = runner.score_record

    def slow(*args):
        time.sleep(.005)
        return original(*args)

    monkeypatch.setattr(runner, 'score_record', slow)
    directory, summary = runner.run(source, output_dir=tmp_path / 'runs', rate=0, queue_size=1)
    assert read_scores(directory).session_id.astype(str).tolist() == [str(i) for i in range(12)]
    assert summary['read'] == summary['scored'] == 12
    assert summary['queue_high_water'] <= 1
    assert not any(t.name == 'csv-replay' for t in threading.enumerate())


@pytest.mark.parametrize('problem', ['writer', 'worker'])
def test_fatal_consumer_failure_stops_producer(raw, tmp_path, monkeypatch, problem):
    source = write_input(tmp_path / 'input.csv', [raw] * 20)
    if problem == 'writer':
        original = csv.DictWriter.writerow

        def fail_write(self, record):
            if record.get('source_row') == 1:
                raise OSError('disk full')
            return original(self, record)

        monkeypatch.setattr(csv.DictWriter, 'writerow', fail_write)
        error = OSError
    else:
        original = runner.score_record

        def fail_score(model, positive_index, record):
            if record['session_id'] != 'startup-probe':
                raise RuntimeError('worker bug')
            return original(model, positive_index, record)

        monkeypatch.setattr(runner, 'score_record', fail_score)
        error = RuntimeError
    with pytest.raises(error):
        runner.run(source, output_dir=tmp_path / 'runs', rate=0, queue_size=1)
    assert not any(t.name == 'csv-replay' for t in threading.enumerate())
    summary = json.loads(next((tmp_path / 'runs').glob('*/summary.json')).read_text())
    assert summary['status'] == 'failed'
    assert summary['exit_code'] == 1


def test_programmatic_stop_drains_received_records(raw, tmp_path, monkeypatch):
    source = write_input(tmp_path / 'input.csv', [raw] * 40)
    stopped = threading.Event()
    original = runner.score_record
    calls = []

    def stop_after_three(model, index, record):
        score = original(model, index, record)
        if record['session_id'] != 'startup-probe':
            calls.append(1)
            if len(calls) == 3:
                stopped.set()
        return score

    monkeypatch.setattr(runner, 'score_record', stop_after_three)
    _, summary = runner.run(source, output_dir=tmp_path / 'runs', rate=0,
                            queue_size=1, stop_event=stopped)
    assert summary['status'] == 'interrupted'
    assert summary['exit_code'] == 130
    assert 3 <= summary['scored'] < 40
    assert summary['read'] == summary['scored']


@pytest.mark.parametrize('change', ['missing_header', 'duplicate_header', 'missing_model', 'corrupt_model'])
def test_startup_errors_leave_no_run(raw, tmp_path, change):
    source = write_input(tmp_path / 'input.csv', [raw])
    model = MODEL
    if change == 'missing_header':
        source = write_input(source, [{k: v for k, v in raw.items() if k != 'event_ts'}])
    elif change == 'duplicate_header':
        source.write_text('session_id,session_id\na,b\n')
    elif change == 'missing_model':
        model = tmp_path / 'absent.joblib'
    else:
        model = tmp_path / 'broken.joblib'
        model.write_bytes(b'not a model')
    with pytest.raises(Exception):
        runner.run(source, model, tmp_path / 'runs', rate=0)
    assert not (tmp_path / 'runs').exists()


def test_metadata_version_mismatch(tmp_path):
    path = tmp_path / 'model.joblib'
    path.write_bytes(MODEL.read_bytes())
    metadata = json.loads(MODEL.with_suffix('.metadata.json').read_text())
    metadata['library_versions']['scikit-learn'] = '0.0.0'
    path.with_suffix('.metadata.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='version mismatch'):
        runner.load_model(path)


def test_positive_class_and_startup_probe_validation(monkeypatch):
    model = joblib.load(MODEL)
    monkeypatch.setattr(runner.joblib, 'load', lambda _: model)
    model.named_steps['classifier'].classes_ = np.array([0, 2])
    with pytest.raises(ValueError, match='positive class'):
        runner.load_model(MODEL)
    model.named_steps['classifier'].classes_ = np.array([0, 1])
    monkeypatch.setattr(model, 'predict_proba', lambda _: np.array([[np.nan, np.nan]]))
    with pytest.raises(RecordError, match='nonfinite'):
        runner.load_model(MODEL)


@pytest.mark.parametrize('rate,size', [(-1, 1), (float('nan'), 1), (float('inf'), 1), (0, 0)])
def test_invalid_configuration(rate, size):
    with pytest.raises(ValueError, match='rate'):
        runner.run(rate=rate, queue_size=size)


def test_cli_precedence_and_failure(tmp_path, monkeypatch):
    monkeypatch.setenv('STREAM_RATE', '5')
    monkeypatch.setenv('STREAM_QUEUE_SIZE', '2')
    assert parse_args(['--rate', '0']).rate == 0
    assert parse_args([]).queue_size == 2
    result = subprocess.run([sys.executable, '-m', 'src.streaming', '--model',
                             str(tmp_path / 'absent')], capture_output=True, text=True, timeout=30)
    assert result.returncode == 1
    assert 'Stream failed' in result.stderr


def test_producer_csv_failure_is_fatal_and_threads_stop(raw, tmp_path):
    source = write_input(tmp_path / 'input.csv', [raw])
    with source.open('a') as f:
        f.write('"unterminated CSV record\n')
    with pytest.raises(RuntimeError, match='producer failed'):
        runner.run(source, output_dir=tmp_path / 'runs', rate=0, queue_size=1)
    summary = json.loads(next((tmp_path / 'runs').glob('*/summary.json')).read_text())
    assert summary['status'] == 'failed'
    assert summary['scored'] == 1
    assert not any(t.name == 'csv-replay' for t in threading.enumerate())


def test_all_rejected_is_reported_as_failure(raw, tmp_path):
    source = write_input(tmp_path / 'input.csv', [dict(raw, session_id='')])
    with pytest.raises(RuntimeError, match='No records could be scored'):
        runner.run(source, output_dir=tmp_path / 'runs', rate=0)
    summary = json.loads(next((tmp_path / 'runs').glob('*/summary.json')).read_text())
    assert (summary['read'], summary['rejected']) == (1, 1)


@pytest.mark.skipif(sys.platform == 'win32', reason='POSIX subprocess SIGINT; event shutdown tested on Windows')
def test_sigint_drains_and_exits_130(raw, tmp_path):
    source = write_input(tmp_path / 'input.csv', [raw] * 40)
    process = subprocess.Popen([sys.executable, '-m', 'src.streaming', '--input', str(source),
        '--output-dir', str(tmp_path / 'runs'), '--rate', '5'], stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            outputs = list((tmp_path / 'runs').glob('*/scored_sessions.csv'))
            if outputs and len(outputs[0].read_text().splitlines()) > 1:
                break
            if process.poll() is not None:
                pytest.fail(process.communicate()[1])
            time.sleep(.05)
        else:
            pytest.fail('stream did not start in 30 seconds')
        process.send_signal(signal.SIGINT)
        _, stderr = process.communicate(timeout=15)
        assert process.returncode == 130, stderr
        summary = json.loads(next((tmp_path / 'runs').glob('*/summary.json')).read_text())
        assert summary['status'] == 'interrupted'
        assert 0 < summary['read'] == summary['scored'] < 40
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()

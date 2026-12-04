import json
import joblib
import numpy as np
import pytest
import os
import subprocess
import sys
from sklearn.model_selection import GroupKFold
from src.training.pipeline_builder import build_pipeline, NOISE
from src.training.data_loading import load_training_data
from src.training.train import train, analyze_noise_columns
from src.training.clean import clean


@pytest.mark.parametrize('excluded', [None, [], NOISE[:1]])
def test_pipeline_roundtrip(sample, tmp_path, excluded):
    X, y = sample.drop(columns='label'), sample.label
    X['sensor_payload'] = None  # Entire parser branch missing at fit time.
    model = build_pipeline(excluded).fit(X, y)
    count = 50 + (0 if excluded is None else 3 - len(excluded))
    assert model[:-1].transform(X).shape == (len(X), count)
    assert len(model[:-1].get_feature_names_out()) == count
    assert np.isfinite(model[:-1].transform(X)).all()
    X.loc[0, 'connection_type'] = 'new-network'
    scores = model.predict_proba(X)
    assert ((scores >= 0) & (scores <= 1)).all()
    np.testing.assert_allclose(scores.sum(axis=1), 1)
    assert set(model.predict(X)) <= {0, 1}
    path = tmp_path / 'model.joblib'
    joblib.dump(model, path)
    np.testing.assert_array_equal(joblib.load(path).predict_proba(X), scores)


def test_group_boundaries(sample):
    for tr, va in GroupKFold(5).split(sample, sample.label, sample.account_id):
        assert set(sample.account_id.iloc[tr]).isdisjoint(sample.account_id.iloc[va])


@pytest.mark.parametrize('problem', ['column', 'label', 'account', 'numeric', 'empty'])
def test_validation_errors(sample, tmp_path, problem):
    if problem == 'column':
        sample = sample.drop(columns='event_ts')
    elif problem == 'label':
        sample.loc[0, 'label'] = 2
    elif problem == 'account':
        sample['account_id'] = 'one'
    elif problem == 'numeric':
        sample['battery_level'] = sample['battery_level'].astype(object)
        sample.loc[0, 'battery_level'] = 'bad'
    else:
        sample = sample.iloc[:0]
    sample.to_csv(tmp_path / 'sessions_train.csv', index=False)
    with pytest.raises(ValueError):
        load_training_data(tmp_path)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match='not found'):
        load_training_data(tmp_path)


def test_training_reports(sample, tmp_path):
    sample.to_csv(tmp_path / 'sessions_train.csv', index=False)
    model, metadata = train(tmp_path, tmp_path / 'models', tmp_path / 'output')
    assert metadata['training_samples'] == len(sample)
    assert metadata['feature_count'] == len(model[:-1].get_feature_names_out())
    for filename in ['metrics.json', 'noise_analysis.json', 'feature_importance.json', 'performance_report.json']:
        assert json.loads((tmp_path / 'output' / filename).read_text())
    loaded = joblib.load(tmp_path / 'models' / 'suspicious_sessions.joblib')
    np.testing.assert_array_equal(model.predict(sample), loaded.predict(sample))
    clean(tmp_path)
    assert (tmp_path / 'models' / 'suspicious_sessions.joblib').exists()
    assert (tmp_path / 'sessions_train.csv').exists()
    assert not list((tmp_path / 'output').iterdir())


def test_noise_deterministic(sample):
    assert analyze_noise_columns(sample, sample.label) == analyze_noise_columns(sample, sample.label)


def test_empty_categorical_column(sample):
    sample['connection_type'] = np.nan
    model = build_pipeline().fit(sample, sample.label)
    assert model[:-1].transform(sample).shape == (len(sample), 50)
    assert np.isfinite(model.predict_proba(sample)).all()


def test_cli_error_and_output_precedence(tmp_path):
    environment = dict(os.environ, DATA_PATH=str(tmp_path / 'absent.csv'),
                       OUTPUT_PATH=str(tmp_path / 'environment-output'))
    result = subprocess.run([sys.executable, '-m', 'src.training.train',
                             '--output-path', str(tmp_path / 'cli-output')],
                            env=environment, capture_output=True, text=True)
    assert result.returncode == 1
    assert 'Training CSV not found' in result.stderr
    assert (tmp_path / 'cli-output' / 'training.log').exists()
    assert not (tmp_path / 'environment-output').exists()


def test_single_class_holdout(sample):
    from src.training.train import require_classes
    with pytest.raises(ValueError, match='both classes'):
        require_classes(np.zeros(10), 'validation')


def test_cv_selection_uses_only_training_accounts(sample, tmp_path, monkeypatch):
    import src.training.train as training
    selections = []
    original = training.analyze_noise_columns

    def record(X, y, seed=42, output_path=None):
        selections.append(set(X.account_id))
        return original(X, y, seed, output_path)

    monkeypatch.setattr(training, 'analyze_noise_columns', record)
    sample.to_csv(tmp_path / 'sessions_train.csv', index=False)
    training.train(tmp_path, tmp_path / 'models', tmp_path / 'output')
    for selected, (tr, va) in zip(selections[:5], GroupKFold(5).split(sample, sample.label, sample.account_id)):
        assert selected == set(sample.account_id.iloc[tr])
        assert selected.isdisjoint(sample.account_id.iloc[va])
    assert selections[-1] == set(sample.account_id)

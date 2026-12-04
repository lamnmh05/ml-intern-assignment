"""Generated parser contracts: 100 examples for each property."""
import json
import datetime as dt
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from src.training import features as f
from hypothesis import HealthCheck

settings.register_profile('parsers', max_examples=100, deadline=None)
settings.load_profile('parsers')
PARSERS = [f.parse_event_ts, f.parse_sensor_payload, f.parse_permissions, f.parse_client_ua]
inputs = st.one_of(st.none(), st.text(), st.integers(), st.floats(),
                   st.lists(st.integers(), max_size=5), st.dictionaries(st.text(), st.integers(), max_size=3))


@pytest.mark.parametrize('parser', PARSERS)
@given(value=inputs)
def test_robust_deterministic(parser, value):
    a, b = parser(value), parser(value)
    assert list(a) == list(parser(None))
    assert all(isinstance(v, (float, int)) for v in a.values())
    np.testing.assert_allclose(list(a.values()), list(b.values()), equal_nan=True)
    assert not np.isinf(list(a.values())).any()


@given(st.datetimes(min_value=dt.datetime(1970, 1, 1), max_value=dt.datetime(2100, 12, 31)))
def test_timestamp_ranges(value):
    result = f.parse_event_ts(value.isoformat() + 'Z')
    assert result['hour_of_day'] == value.hour
    assert result['day_of_week'] == value.weekday()
    assert result['is_weekend'] == int(value.weekday() >= 5)
    assert result['day_of_month'] == value.day


@given(st.dictionaries(st.sampled_from(['accel', 'gyro', 'gps', 'mag']),
                       st.tuples(st.floats(-1000, 1000, allow_nan=False),
                                 st.floats(0, 1000, allow_nan=False)), min_size=1))
def test_sensor_consistency(sensors):
    payload = json.dumps({k: {'mean': v[0], 'std': v[1]} for k, v in sensors.items()})
    r = f.parse_sensor_payload(payload)
    assert r['sensor_count'] == len(sensors)
    assert r['max_std'] >= r['min_std'] >= 0
    assert r['mean_of_stds'] >= 0
    assert r['stdev_of_means'] >= 0
    for name, alias in [('accelerometer', 'accel'), ('gyroscope', 'gyro'), ('gps', 'gps'), ('compass', 'mag')]:
        assert r['has_' + name] == int(alias in sensors)
    assert np.isnan(f.parse_sensor_payload(payload[:-1])['sensor_count'])


@given(st.lists(st.sampled_from(['camera', 'sms', 'loc.fine', 'contacts', 'wifi.state']), min_size=1))
def test_permissions_consistency(perms):
    r = f.parse_permissions(';' + ';;'.join(perms) + ';')
    assert r['permission_count'] == len(perms)
    assert 0 <= r['dangerous_permission_count'] <= len(perms)
    assert all(v in (0, 1) for k, v in r.items() if k.startswith('has_'))


@given(st.integers(0, 99), st.integers(0, 99), st.sampled_from(['stable', 'beta', 'dev']))
def test_ua_versions(major, minor, channel):
    r = f.parse_client_ua(f'GCApp/{major}.{minor}.1 (os_c; build={channel})')
    assert r['app_version_major'] == major
    assert r['app_version_minor'] == minor
    assert r['os_family_code'] == 2
    assert r['build_channel_code'] in (0, 1, 2)
    assert all(isinstance(v, int) for v in r.values())


@pytest.mark.parametrize('parser', PARSERS)
@pytest.mark.parametrize('value', [None, np.nan, ''])
def test_null_consistency(parser, value):
    np.testing.assert_allclose(list(parser(value).values()), list(parser(None).values()), equal_nan=True)


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(seed=st.integers(0, 10000), missing=st.booleans())
def test_pipeline_feature_count(sample, seed, missing):
    from src.training.pipeline_builder import build_pipeline
    X = sample.drop(columns='label').copy()
    if missing:
        X['battery_level'] = np.nan
        X['sensor_payload'] = None
    model = build_pipeline(seed=seed).fit(X, sample.label)
    assert model[:-1].transform(X).shape == (len(X), 50)

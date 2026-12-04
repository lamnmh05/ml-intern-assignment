"""Explicit calendar, malformed numeric, and UA regression cases."""
import json
import numpy as np
import pytest
from src.training import features as f


@pytest.mark.parametrize('timestamp,hour,day', [
    ('2024-01-15T23:59:59Z', 23, 15), ('2024-01-16T00:00:00Z', 0, 16),
    ('2024-02-29T12:00:00Z', 12, 29), ('2024-01-16T01:00:00+02:00', 23, 15)])
def test_calendar(timestamp, hour, day):
    r = f.parse_event_ts(timestamp)
    assert r['hour_of_day'] == hour and r['day_of_month'] == day


@pytest.mark.parametrize('value', ['NaT', '', 'bad', 123, [], {}, None])
def test_invalid_timestamp(value):
    assert all(np.isnan(v) for v in f.parse_event_ts(value).values())


@pytest.mark.parametrize('std', [-1, float('inf'), float('nan'), 'bad'])
def test_invalid_sensor_std(std):
    r = f.parse_sensor_payload(json.dumps({'accel': {'mean': -2, 'std': std}}))
    assert all(np.isnan(v) for v in r.values())


def test_negative_mean():
    r = f.parse_sensor_payload('{"accel":{"mean":-2,"var":4}}')
    assert r['mean_of_means'] == -2 and r['mean_of_stds'] == 2


@pytest.mark.parametrize('ua,major,minor,channel', [
    ('gcapp-4.0.8-STABLE os_a', 4, 0, 0),
    ('GCApp/3.1.1 (os_c; build=beta)', 3, 1, 1),
    ('OS_A GCApp v4.8.1 [internal]', 4, 8, 2),
    ('GCApp/4 (os_a)', 4, -1, -1), ('unknown', -1, -1, -1)])
def test_ua_formats(ua, major, minor, channel):
    r = f.parse_client_ua(ua)
    assert (r['app_version_major'], r['app_version_minor'], r['build_channel_code']) == (major, minor, channel)

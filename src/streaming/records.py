"""Serving-only input normalization; learned transformations stay in the model."""
import math

import numpy as np

from src.training.features import (parse_client_ua, parse_event_ts,
                                   parse_permissions, parse_sensor_payload)
from src.training.pipeline_builder import CATEGORICAL, NOISE, NUMERIC


class RecordError(ValueError):
    """A record can be rejected without abandoning the stream."""


def normalize_record(raw):
    """Return a model input and observable quality flags, without fitting anything."""
    if None in raw or any(value is None for value in raw.values()):
        raise RecordError('CSV record has a different field count from its header')
    if not raw.get('session_id', '').strip():
        raise RecordError('session_id is missing')
    record = dict(raw)
    flags = []
    for column in NUMERIC + NOISE:
        if column not in record:
            continue
        value = record[column]
        if not value.strip() and column in ('battery_level', 'sensor_consistency'):
            record[column] = np.nan
            continue
        try:
            number = float(value)
            if not math.isfinite(number):
                raise ValueError('nonfinite')
        except (ValueError, TypeError, OverflowError):
            number = np.nan
            flags.append(f'invalid_numeric:{column}')
        record[column] = number
    for column in CATEGORICAL:
        if column in record and not record[column].strip():
            record[column] = np.nan
    for column, parser in [('event_ts', parse_event_ts),
                           ('sensor_payload', parse_sensor_payload),
                           ('granted_permissions', parse_permissions)]:
        if all(np.isnan(value) for value in parser(record.get(column)).values()):
            flags.append(f'unusable:{column}')
    if any(value == -1 for value in parse_client_ua(record.get('client_ua')).values()):
        flags.append('unknown:client_ua')
    return record, flags

"""Small realistic, account-grouped training fixture."""
import json
import numpy as np
import pandas as pd
import pytest
from src.training.pipeline_builder import NUMERIC, NOISE, CATEGORICAL, CATEGORIES


@pytest.fixture
def sample():
    rng = np.random.RandomState(42)
    n = 60
    df = pd.DataFrame({c: rng.uniform(0, 10, n) for c in NUMERIC + NOISE})
    df['session_id'] = [f's{i}' for i in range(n)]
    df['account_id'] = [f'a{i // 6}' for i in range(n)]
    df['label'] = [0, 1] * (n // 2)
    df['event_ts'] = ['2024-02-29T23:00:00Z'] * n
    df['sensor_payload'] = [json.dumps({'accel': {'mean': -1, 'var': .25}})] * n
    df['granted_permissions'] = ['camera;loc.fine'] * n
    df['client_ua'] = ['GCApp/3.1.1 (os_c; build=stable)'] * n
    for col, values in zip(CATEGORICAL, CATEGORIES):
        df[col] = [values[i % len(values)] for i in range(n)]
    df.loc[0, ['battery_level', 'sensor_consistency']] = np.nan
    return df

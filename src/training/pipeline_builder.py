"""Single preprocessing/classification pipeline using the actual CSV schema."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .transformers import (EventTsTransformer, SensorPayloadTransformer,
                           PermissionsTransformer, ClientUATransformer)

RAW = ['event_ts', 'sensor_payload', 'granted_permissions', 'client_ua']
NUMERIC = ['handshake_ms', 'retry_count', 'sensor_consistency', 'session_duration_s',
           'scan_duration_ms', 'visible_network_count', 'battery_level',
           'storage_free_ratio', 'ram_used_ratio', 'process_count', 'step_ratio', 'hour_of_day']
CATEGORICAL = ['connection_type', 'os_family', 'app_build_channel']
NOISE = ['noise_a', 'noise_b', 'noise_c']
CATEGORIES = [['cellular', 'ethernet', 'unknown', 'wifi'],
              ['os_a', 'os_b', 'os_c'], ['beta', 'internal', 'stable']]


def numeric_pipeline(parser=None):
    """Impute before scaling, preserving features missing in an entire fold."""
    steps = [] if parser is None else [('parse', parser)]
    return Pipeline(steps + [('impute', SimpleImputer(strategy='mean', keep_empty_features=True)),
                             ('scale', StandardScaler())])


def build_pipeline(noise_columns_exclude: list[str] | None = None, seed: int = 42) -> Pipeline:
    """Build an unfitted pipeline; None excludes all noise, [] keeps all noise."""
    excluded = set(NOISE if noise_columns_exclude is None else noise_columns_exclude)
    branches = [(name, numeric_pipeline(parser), [column]) for name, parser, column in zip(
        ['timestamp', 'sensors', 'permissions', 'ua'],
        [EventTsTransformer(), SensorPayloadTransformer(), PermissionsTransformer(), ClientUATransformer()], RAW)]
    branches += [('numeric', numeric_pipeline(), NUMERIC + [c for c in NOISE if c not in excluded]),
                 ('categorical', Pipeline([
                     ('impute', SimpleImputer(strategy='most_frequent', keep_empty_features=True)),
                     ('encode', OneHotEncoder(categories=CATEGORIES, handle_unknown='ignore', sparse_output=False))]), CATEGORICAL)]
    return Pipeline([('features', ColumnTransformer(branches)),
                     ('classifier', LogisticRegression(class_weight='balanced', random_state=seed, max_iter=1000))])

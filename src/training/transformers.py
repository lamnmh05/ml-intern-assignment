"""Importable, stateless raw-column transformers for training and scoring."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from . import features


class ParserTransformer(BaseEstimator, TransformerMixin):
    """Turn one raw column into a stable, named numeric matrix."""
    parser = None

    def fit(self, X: pd.DataFrame | np.ndarray, y=None) -> 'ParserTransformer':
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        values = X.iloc[:, 0] if isinstance(X, pd.DataFrame) else pd.Series(np.asarray(X).reshape(-1))
        return pd.json_normalize(values.apply(self.parser).tolist()).to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(list(self.parser(None)), dtype=object)


class EventTsTransformer(ParserTransformer):
    """Extract UTC calendar features."""
    parser = staticmethod(features.parse_event_ts)


class SensorPayloadTransformer(ParserTransformer):
    """Extract sensor aggregates and presence flags."""
    parser = staticmethod(features.parse_sensor_payload)


class PermissionsTransformer(ParserTransformer):
    """Extract permission counts and flags."""
    parser = staticmethod(features.parse_permissions)


class ClientUATransformer(ParserTransformer):
    """Extract app version and platform codes."""
    parser = staticmethod(features.parse_client_ua)

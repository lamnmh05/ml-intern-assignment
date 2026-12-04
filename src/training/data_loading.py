"""Read-only CSV loading and validation."""
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from .pipeline_builder import RAW, NUMERIC, CATEGORICAL, NOISE


def load_training_data(data_path: str | Path = 'data') -> pd.DataFrame:
    """Load the labelled CSV, validate its schema, and log missingness."""
    path = Path(data_path)
    if path.is_dir():
        path = path / 'sessions_train.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Training CSV not found: {path}')
    logging.info('Loading training CSV: %s', path)
    df = pd.read_csv(path)
    required = RAW + NUMERIC + CATEGORICAL + NOISE + ['session_id', 'account_id', 'label']
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    if df.empty or df.label.isna().any() or set(df.label.unique()) != {0, 1}:
        raise ValueError('label must contain both binary classes 0 and 1 without missing values')
    if df.account_id.isna().any() or df.account_id.nunique() < 5:
        raise ValueError('account_id must be non-null with at least 5 distinct groups')
    for column in NUMERIC + NOISE:
        values = pd.to_numeric(df[column], errors='coerce')
        if (df[column].notna() & values.isna()).any() or np.isinf(values).any():
            raise ValueError(f'Invalid numeric values in {column}')
    logging.info('Data shape=%s; dtypes=%s; missing percentages=%s', df.shape,
                 df.dtypes.astype(str).to_dict(), (df.isna().mean() * 100).to_dict())
    return df

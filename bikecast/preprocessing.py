"""Data preparation shared by training (train.py) and serving (the predictor).

Keeping it in one place prevents training-serving skew.
"""

import numpy as np
import pandas as pd

CAT_FEATURES = ["season", "month", "hour", "weather", "day_type"]
NUM_FEATURES = ["temp", "feel_temp", "humidity", "windspeed"]


def add_day_type(df: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering (training only): merge `holiday` and `workingday`."""
    out = df.copy() # Avoiding Side Effects 
    day_type = np.select(
        [out["holiday"] == 1, out["workingday"] == 1],
        ["holiday", "working_day"],
        default="weekend",
    )
    out.insert(0, "day_type", day_type)
    return out.drop(columns=["holiday", "workingday"])


def encode_training(X: pd.DataFrame) -> pd.DataFrame: 
    """One-hot encode the categorical features, dropping the first category (dummy encoding)."""
    return pd.get_dummies(X, columns=CAT_FEATURES, drop_first=True, dtype=float)


def encode_request(features: dict, columns: list[str]) -> pd.DataFrame:
    """Encode one request into the same columns, in the same order, as training."""
    # No drop_first here: with a single row it would delete the only dummy column.
    row = pd.get_dummies(pd.DataFrame([features]), columns=CAT_FEATURES, dtype=float)
    return row.reindex(columns=columns, fill_value=0.0)



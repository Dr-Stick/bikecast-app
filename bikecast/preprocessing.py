"""Data preparation shared by training (train.py) and serving (the predictor).

Keeping it in one place prevents training-serving skew.
"""

import numpy as np
import pandas as pd

CAT_FEATURES = ["season", "month", "hour", "weather", "day_type"]
NUM_FEATURES = ["temp", "feel_temp", "humidity", "windspeed"]

SEASON_MAP = {
    1: "winter",
    2: "spring",
    0: "summer",
    3: "fall",
}
WEATHER_MAP = {
    0: "clear",
    2: "mist",
    3: "light_rain",
    1: "heavy_rain",
}


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering (training only): merge `holiday` and `workingday`."""
    out = df.copy()  # Avoiding Side Effects
    day_type = np.select(
        [out["holiday"] == 1, out["workingday"] == 1],
        ["holiday", "working_day"],
        default="weekend",
    )
    out.insert(0, "day_type", day_type)
    out = out.drop(columns=["holiday", "workingday"])
    out["season"] = out["season"].replace(SEASON_MAP)
    out["weather"] = out["weather"].replace(WEATHER_MAP)
    return out


def add_interactions(encoded):
    """Add hour x day_type columns, so each day type has its own hourly pattern."""
    hour_cols = [c for c in encoded.columns if c.startswith("hour_")]
    day_cols = [c for c in encoded.columns if c.startswith("day_type_")]
    interactions = {f"{h} x {d}": encoded[h] * encoded[d] for h in hour_cols for d in day_cols}
    return pd.concat([encoded, pd.DataFrame(interactions, index=encoded.index)], axis=1)


def encode_training(X: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode the categorical features, dropping the first category (dummy encoding)."""
    encoded = pd.get_dummies(X, columns=CAT_FEATURES, drop_first=True, dtype=float)
    return add_interactions(encoded)


def encode_request(features: dict, columns: list[str]) -> pd.DataFrame:
    """Encode one request into the same columns, in the same order, as training."""
    row_df = pd.DataFrame([features])
    row_df["season"] = row_df["season"].replace(SEASON_MAP)
    row_df["weather"] = row_df["weather"].replace(WEATHER_MAP)
    # No drop_first here: with a single row it would delete the only dummy column.
    row = pd.get_dummies(row_df, columns=CAT_FEATURES, dtype=float)
    row = add_interactions(row)
    return row.reindex(columns=columns, fill_value=0.0)

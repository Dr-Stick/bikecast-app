"""Train the bike demand model once, save it, then prove it runs.

Takes the place of prefetch.py: it trains the model instead of downloading one.
Run from the project folder: uv run python train.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from bikecast.preprocessing import (
    CAT_FEATURES,
    NUM_FEATURES,
    encode_request,
    encode_training,
    prepare_features,
)

MODELS_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODELS_DIR / "bike_regressor.joblib"
METADATA_PATH = MODELS_DIR / "bike_regressor.json"
VERSION = "1.0.0"


def evaluate(y_true, y_pred) -> dict:
    """Return MAE, RMSE and R2."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    print("1/3 Loading the data ...")
    ds = load_dataset("inria-soda/tabular-benchmark", "reg_cat_Bike_Sharing_Demand")
    df = ds["train"].to_pandas()

    print("2/3 Training Linear Regression ...")
    df_model = prepare_features(df)
    X = df_model.drop(columns=["count", "year"])
    y = df_model["count"]
    X_encoded = encode_training(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.33, random_state=10
    )
    scaler = StandardScaler()
    model = LinearRegression()
    model.fit(scaler.fit_transform(X_train), y_train)

    metrics = evaluate(y_test, model.predict(scaler.transform(X_test)))
    baseline = evaluate(y_test, np.full(len(y_test), y_train.mean()))
    for name, m in [("Baseline (mean)", baseline), ("Linear Regression", metrics)]:
        print(f"    {name:18} MAE {m['mae']:.1f} | RMSE {m['rmse']:.1f} | R2 {m['r2']:.3f}")

    artifact = {
        "model": model,
        "scaler": scaler,
        "columns": list(X_encoded.columns),
        "cat_features": CAT_FEATURES,
        "input_columns": list(X.columns),
        "name": "Linear Regression",
        "choices": {c: sorted(df_model[c].unique().tolist()) for c in CAT_FEATURES},
        "defaults": {c: float(df[c].median()) for c in NUM_FEATURES},
    }
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    metadata = {"version": VERSION, "features": list(X.columns), "metrics": metrics}
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("3/3 Test run with the saved model ...")
    loaded = joblib.load(MODEL_PATH)
    sample = {
        "day_type": "working_day", "season": "spring", "month": 6, "hour": 8, "weather": "clear",
        "temp": 22.0, "feel_temp": 25.0, "humidity": 0.5, "windspeed": 10.0,
    }
    row = encode_request(sample, loaded["columns"])
    count = max(0.0, loaded["model"].predict(loaded["scaler"].transform(row))[0])
    print(f"    working day at 8:00 -> {count:.0f} bikes")
    print(f"Setup complete. Saved to {MODELS_DIR}")


if __name__ == "__main__":
    main()
"""Scratch script: load the real predictor and run it on sample requests.

Run from the project folder: uv run python try_predictor.py
"""

from bikecast.config import Settings
from bikecast.predictors import JoblibPredictor
from bikecast.schemas import PredictionRequest

# Conditions shared by all samples (season 2 = spring, weather 0 = clear).
SAMPLE_CONDITIONS = {"season": 2, "month": 6, "weather": 0,
                     "temp": 22.0, "feel_temp": 25.0, "humidity": 0.5, "windspeed": 10.0}

settings = Settings()
predictor = JoblibPredictor(settings.model_path, settings.metadata_path)
print(f"Loaded {predictor.model_id}")

for name, workingday, hour in [("working_day", 1, 8), ("weekend", 0, 8), ("working_day", 1, 3)]:
    request = PredictionRequest(**SAMPLE_CONDITIONS, holiday=0, workingday=workingday, hour=hour)
    count = predictor.predict(request)
    print(name, "at", hour, "->", round(count), "bikes")
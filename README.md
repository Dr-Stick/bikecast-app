# BikeCast

BikeCast predicts hourly bike rentals from time, day type, weather, and temperature using a scikit-learn **LinearRegression** model. It adapts the Project 01 structure: configuration, a real and fake predictor, a shared service, a JSON API, and a Gradio form.

## Set up and run

From the `week4/bikecast-app` directory:

```bash
uv sync
uv run python train.py
uv run uvicorn bikecast.api:create_app_with_ui --factory
```

Training downloads the [Bike Sharing Demand dataset](https://huggingface.co/datasets/inria-soda/tabular-benchmark) (`reg_cat_Bike_Sharing_Demand`) if it is not already cached. It writes `models/bike_regressor.joblib` and `models/bike_regressor.json`. If those files are already present, you can skip training. Run the app locally at <http://127.0.0.1:8000/ui>; the API documentation is at <http://127.0.0.1:8000/docs>.

To serve only the API, replace `create_app_with_ui` with `create_app` in the Uvicorn command. To run the tests:

```bash
uv run pytest -q
```

The project needs Python 3.12 or newer. Do not include `.venv` when submitting the project.

## Predict through the API

`POST /predict` accepts JSON with one field per input feature:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "season": 2,
    "month": 5,
    "hour": 8,
    "holiday": 0,
    "workingday": 1,
    "weather": 0,
    "temp": 22.0,
    "feel_temp": 24.0,
    "humidity": 0.5,
    "windspeed": 10.0
  }'
```

The response contains `request_id`, `model_id`, and `predicted_count`. The same request ID is returned in the `X-Request-ID` response header; callers may provide a safe `X-Request-ID` of their own. Missing or invalid fields receive HTTP 422. `holiday` and `workingday` cannot both be `1`. Humidity is a **fraction from 0 to 1** in the API, while the UI asks for a percentage.

The predictor uses the saved scaler and training-column order before inference. The service writes one JSONL record for each prediction it handles to `logs/requests.jsonl`; the API and UI use that same service. The real predictor clamps negative predictions to zero and rounds to two decimal places.

Model and log paths can be overridden with `BIKECAST_MODEL_PATH`, `BIKECAST_METADATA_PATH`, and `BIKECAST_LOG_PATH`. The page title uses `BIKECAST_APP_TITLE`. Tests inject `FakePredictor`, so they do not need to load the trained model.

## Short report

**Data and features.** Training uses the `train` split of `inria-soda/tabular-benchmark`, configuration `reg_cat_Bike_Sharing_Demand`, to predict the numeric `count` column. `train.py` drops `year` because the dataset covers only two years. It combines `holiday` and `workingday` into `day_type`, encodes categorical features (including hour and month), adds hour-by-day-type interactions, and fits a `StandardScaler` on the training portion. The train/test split is fixed (`test_size=0.33`, `random_state=10`).

**Test-set results.** The baseline always predicts the *training-set mean*. Linear-regression results below match `models/bike_regressor.json`; baseline results were computed with the same split and `train.py` evaluation formula.

| Predictor | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Training-mean baseline | 143.35 | 180.44 | −0.0001 |
| Linear regression | 64.97 | 88.48 | 0.7595 |

**Largest coefficients.** The fitted, standardized model's largest positive coefficients include `hour_8 x day_type_working_day` (about **+56.6**), `hour_18 x day_type_working_day` (**+46.4**), `hour_17 x day_type_working_day` (**+42.7**), and `temp` (**+41.1**). This is consistent with higher demand around working-day commute hours and warmer conditions. Because the inputs are scaled and the model includes interaction terms, these numbers describe contributions per standardized feature—not a standalone increase of that many rentals from changing an hour or one degree. They are associations, not causal effects.

## Project layout

- `train.py` — train, compare against the mean baseline, and save the model and metadata.
- `try_predictor.py` — run the saved predictor on a few sample requests without starting the API.
- `models/` — saved joblib model bundle and JSON metadata.
- `bikecast/__init__.py` — package definition and project-root path.
- `bikecast/config.py` — environment-based app, model, metadata, and log settings.
- `bikecast/preprocessing.py` — feature preparation shared by training and inference.
- `bikecast/predictors.py` — real joblib predictor and fake predictor for tests.
- `bikecast/service.py` — validation, inference orchestration, and logging.
- `bikecast/logs.py` — thread-safe JSONL log writer.
- `bikecast/schemas.py`, `bikecast/api.py` — request/response contract and FastAPI routes.
- `bikecast/ui.py` — Gradio form mounted at `/ui`.
- `bikecast/device.py` — unused device-selection code carried over from the detector project.
- `tests/` — API tests using the fake predictor.

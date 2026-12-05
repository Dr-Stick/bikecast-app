"""Web UI front door: a Gradio form that calls the same BikeCast service.

The UI only collects the inputs, turns them into the fields of
PredictionRequest (schemas.py), and calls a predict function. It never loads
the model itself, so it works with the real service (through the API) or with
the fake predictor for testing.
"""

import uuid
from typing import Any, Callable

import gradio as gr

from bikecast.config import Settings

# ----------------------------------------------------------------- colors
MINT = "#EEF7F2"   # background (from the presentation)
TEAL = "#4DB6A9"   # buttons and highlights
NAVY = "#2F4858"   # titles and text

# ----------------------------------------------------------------- choices
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

DAY_TYPES = ["Workday", "Weekend", "Holiday"]

# Shown to the user from mild to severe, but each label sends the code the
# model was trained on (dataset codes: 0 clear, 1 heavy rain, 2 mist, 3 rain).
WEATHER = {"Clear": 0, "Mist": 2, "Light rain": 3, "Heavy rain": 1}

# Season code the dataset uses for each month
# (dataset codes: 0 fall, 1 spring, 2 summer, 3 winter).
# Check with: df.groupby("month")["season"].agg(lambda s: s.mode()[0])
SEASON_OF_MONTH = {1: 1, 2: 1, 3: 1,      # spring
                   4: 2, 5: 2, 6: 2,      # summer
                   7: 0, 8: 0, 9: 0,      # fall
                   10: 3, 11: 3, 12: 3}   # winter

CSS = f"""
:root, .gradio-container {{
    --color-accent: {TEAL};
    --color-accent-soft: #E1F5EE;
    --slider-color: {TEAL};
    --checkbox-background-color-selected: {TEAL};
    --checkbox-border-color-selected: {TEAL};
    --checkbox-border-color-focus: {TEAL};
    --button-primary-background-fill: {TEAL};
    --button-primary-background-fill-hover: #3FA396;
}}
.gradio-container {{ background: {MINT} !important; }}
.section-title h3 {{ color: {NAVY}; margin: 8px 0 0 4px; }}
#title h1 {{ color: {NAVY}; margin-bottom: 0; }}
#title p {{ color: #4A6B7C; margin-top: 4px; }}
#predict-btn {{ background: {TEAL} !important; border: none !important;
               color: white !important; font-size: 16px !important; }}
#result {{ background: {NAVY}; color: white; border-radius: 12px;
          padding: 18px 22px; }}
#result .big {{ font-size: 28px; font-weight: 600; color: white !important; }}
#result .small {{ font-size: 13px; color: #C9E3DC !important; }}
"""

# A predict function takes (features, request_id) and returns either a
# PredictionResult (real service) or a plain dict (fake predictor).
PredictFn = Callable[[dict, str], Any]


def build_features(day_type: str, month_name: str, hour: float, weather: str,
                   temp: float, feel_temp: float, humidity: float,
                   windspeed: float) -> dict:
    """Turn the form inputs into the 10 fields of PredictionRequest."""
    month = MONTHS.index(month_name) + 1
    return {
        "season": SEASON_OF_MONTH[month],
        "month": month,
        "hour": int(hour),
        "holiday": 1 if day_type == "Holiday" else 0,
        "workingday": 1 if day_type == "Workday" else 0,
        "weather": WEATHER[weather],
        "temp": float(temp),
        "feel_temp": float(feel_temp),
        "humidity": float(humidity) / 100,   # the model expects 0-1, users think in %
        "windspeed": float(windspeed),
    }


def to_dict(result: Any) -> dict:
    """The real service returns a Pydantic object, the fake returns a dict."""
    return result.model_dump() if hasattr(result, "model_dump") else dict(result)


def demand_label(count: float) -> str:
    if count > 450:
        return "Very busy, likely a rush hour"
    if count > 220:
        return "Busy hour"
    if count > 80:
        return "Normal demand"
    return "Quiet hour"


def result_html(count: float, request_id: str) -> str:
    bikes = max(0, round(count))   # a linear model can go below zero at night
    return (
        '<div id="result">'
        '<div class="small">Predicted rentals</div>'
        f'<div class="big">🚲 About {bikes} bikes</div>'
        f'<div class="small">{demand_label(count)} · request {request_id}</div>'
        "</div>"
    )


def error_html(message: str) -> str:
    return f'<div id="result"><div class="big">⚠️ {message}</div></div>'


def fake_predict(features: dict, request_id: str) -> dict:
    """Stand-in for testing without the model. Returns made-up numbers."""
    rush = features["workingday"] and features["hour"] in (8, 17, 18)
    count = 450.0 if rush else 150.0
    return {"request_id": request_id, "model_id": "fake",
            "predicted_count": count}


def run_prediction(predict: PredictFn, *inputs) -> tuple[str, dict]:
    """What happens when the user clicks Predict (kept outside for testing)."""
    request_id = f"ui-{uuid.uuid4().hex[:12]}"
    features = build_features(*inputs)
    try:
        result = to_dict(predict(features, request_id))
    except gr.Error:
        raise                                  # invalid input: show pop-up
    except Exception:
        return error_html("Prediction failed. Try again."), {}
    return result_html(result["predicted_count"], request_id), result


def build_ui(predict: PredictFn, settings: Settings | None = None) -> gr.Blocks:
    """Entry point used by api.py: build_ui(predict_for_ui, settings=settings).

    The predict function calls the shared PredictionService, so the UI and
    the API always go through the same validation and logging code.
    """
    from bikecast.service import InputError   # imported here so the UI can
                                              # still run alone with the fake
    def safe_predict(features: dict, request_id: str):
        try:
            return predict(features, request_id)
        except InputError as exc:
            raise gr.Error(str(exc)) from exc   # shows a friendly pop-up

    return create_blocks(safe_predict, settings)


def create_blocks(predict: PredictFn, settings: Settings | None = None) -> gr.Blocks:
    """Build the page around any predict function (real service or fake)."""
    settings = settings or Settings()

    def on_predict(*inputs):
        return run_prediction(predict, *inputs)

    def update_feels_like(temperature: float):
        return gr.Slider(
            minimum=max(-5, temperature - 5),
            maximum=min(50, temperature + 5),
            value=temperature,
            step=0.5,
        )

    with gr.Blocks(title=settings.app_title) as demo:
        # The styles live inside the page, so they also work when the API
        # mounts this UI inside FastAPI.
        gr.HTML(f"<style>{CSS}</style>")
        gr.HTML(
            f'<div id="title"><h1>🚲 {settings.app_title}</h1>'
            "<p>Predict how many bikes the city needs, hour by hour</p></div>"
        )

        gr.Markdown("### 📅 When", elem_classes="section-title")
        with gr.Group():
            day_type = gr.Radio(DAY_TYPES, value="Workday", label="Day type")
            with gr.Row():
                month = gr.Dropdown(MONTHS, value="May", label="Month")
                hour = gr.Slider(0, 23, value=8, step=1, label="Hour (0–23)")

        gr.Markdown("### 🌤️ Weather", elem_classes="section-title")
        with gr.Group():
            weather = gr.Radio(list(WEATHER), value="Clear", label="Sky")
            with gr.Row():
                temp = gr.Slider(-5, 41, value=20.5, step=0.5,
                                 label="Temperature (°C)")
                feel_temp = gr.Slider(15.5, 25.5, value=20.5, step=0.5,
                                       label="Feels like (°C)")
            temp.change(fn=update_feels_like, inputs=temp, outputs=feel_temp)
            with gr.Row():
                humidity = gr.Slider(0, 100, value=63, step=1, label="Humidity (%)")
                windspeed = gr.Slider(0, 57, value=13, step=1, label="Wind (km/h)")

        predict_btn = gr.Button("Predict", variant="primary", elem_id="predict-btn")
        result = gr.HTML(
            '<div id="result"><div class="small">Predicted rentals</div>'
            '<div class="big">Press Predict</div></div>'
        )
        with gr.Accordion("API response (JSON)", open=False):
            raw = gr.JSON()

        predict_btn.click(
            on_predict,
            inputs=[day_type, month, hour, weather, temp, feel_temp,
                    humidity, windspeed],
            outputs=[result, raw],
        )

    return demo


if __name__ == "__main__":
    # Run the UI alone with the fake predictor:  uv run python -m bikecast.ui
    create_blocks(fake_predict).launch()

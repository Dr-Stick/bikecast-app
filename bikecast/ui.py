"""BikeCast web interface (Gradio).

The UI only collects simple inputs, turns them into the 11 features the model
expects, and calls a predict function. It never loads the model itself, so it
works with the real predictor or with a fake one for testing.
"""

import uuid
from typing import Callable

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
WEATHER = ["Clear", "Cloudy", "Light rain", "Heavy rain"]   # model codes 0-3

# The model was trained on 2011-2012 only, so the UI does not ask for a year.
MODEL_YEAR = 1   # 1 = 2012, the most recent year the model knows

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

PredictFn = Callable[[dict, str], dict]


def month_to_season(month: int) -> int:
    """Season code used in the dataset: 0 winter, 1 spring, 2 summer, 3 fall."""
    if month in (12, 1, 2):
        return 0
    if month in (3, 4, 5):
        return 1
    if month in (6, 7, 8):
        return 2
    return 3


def build_features(day_type: str, month_name: str, hour: int, weather: str,
                   temp: float, humidity: int, windspeed: float) -> dict:
    """Turn the 7 simple UI inputs into the 11 features the model needs."""
    month = MONTHS.index(month_name) + 1
    return {
        "season": month_to_season(month),
        "year": MODEL_YEAR,
        "month": month,
        "hour": int(hour),
        "holiday": 1 if day_type == "Holiday" else 0,
        "workingday": 1 if day_type == "Workday" else 0,
        "weather": WEATHER.index(weather),
        "temp": float(temp),
        "feel_temp": float(temp),        # simple choice: same as real temperature
        "humidity": humidity / 100,      # the model expects 0-1, users think in %
        "windspeed": float(windspeed),
    }


def demand_label(count: float) -> str:
    if count > 450:
        return "Very busy, likely a rush hour"
    if count > 220:
        return "Busy hour"
    if count > 80:
        return "Normal demand"
    return "Quiet hour"


def result_html(count: float, request_id: str) -> str:
    return (
        '<div id="result">'
        '<div class="small">Predicted rentals</div>'
        f'<div class="big">🚲 About {round(count)} bikes</div>'
        f'<div class="small">{demand_label(count)} · request {request_id}</div>'
        "</div>"
    )


def error_html(message: str) -> str:
    return f'<div id="result"><div class="big">⚠️ {message}</div></div>'


def fake_predict(features: dict, request_id: str) -> dict:
    """Stand-in until the real model is ready. Returns made-up numbers."""
    rush = features["workingday"] and features["hour"] in (8, 17, 18)
    count = 450 if rush else 150
    return {"request_id": request_id, "predicted_count": count}


def build_ui(predict: PredictFn, settings: Settings | None = None) -> gr.Blocks:
    """Create the Gradio app. `predict` is the real service or fake_predict."""
    settings = settings or Settings()

    def on_predict(day_type, month_name, hour, weather, temp, humidity, windspeed):
        request_id = f"ui-{uuid.uuid4().hex[:12]}"
        features = build_features(day_type, month_name, hour, weather,
                                  temp, humidity, windspeed)
        try:
            result = predict(features, request_id)
        except Exception:
            return error_html("Prediction failed. Try again."), {}
        return result_html(result["predicted_count"], request_id), result

    with gr.Blocks(title=settings.app_title) as demo:
        # The styles live inside the page, so they also work when the API
        # mounts this UI inside FastAPI (any Gradio version).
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
            weather = gr.Radio(WEATHER, value="Clear", label="Sky")
            with gr.Row():
                temp = gr.Slider(-5, 40, value=22, step=1, label="Temperature (°C)")
                humidity = gr.Slider(0, 100, value=50, step=5, label="Humidity (%)")
                windspeed = gr.Slider(0, 55, value=10, step=1, label="Wind (km/h)")

        predict_btn = gr.Button("Predict", variant="primary", elem_id="predict-btn")
        result = gr.HTML(
            '<div id="result"><div class="small">Predicted rentals</div>'
            '<div class="big">Press Predict</div></div>'
        )
        with gr.Accordion("API response (JSON)", open=False):
            raw = gr.JSON()

        predict_btn.click(
            on_predict,
            inputs=[day_type, month, hour, weather, temp, humidity, windspeed],
            outputs=[result, raw],
        )

    return demo


if __name__ == "__main__":
    # Run the UI alone with the fake predictor:  uv run python -m bikecast.ui
    build_ui(fake_predict).launch()
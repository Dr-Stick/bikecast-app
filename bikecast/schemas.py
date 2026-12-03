"""The data contract of the service: what goes out, in typed form."""

from pydantic import BaseModel, ConfigDict, Field


class PredectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    season: int
    year: int
    month: int = Field(ge=1, le=12)
    hour: int = Field(ge=0, le=23)
    holiday: int = Field(ge=0, le=1)
    workingday: int = Field(ge=0, le=1)
    weather: int
    temp: float
    feel_temp: float
    humidity: float
    windspeed: float


class PredictionResult(BaseModel):
    request_id: str
    model_id: str
    predicted_count: float

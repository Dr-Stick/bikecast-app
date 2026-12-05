"""The data contract of the service: what goes out, in typed form."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    season: int = Field(ge=0, le=3)
    month: int = Field(ge=1, le=12)
    hour: int = Field(ge=0, le=23)
    holiday: int = Field(ge=0, le=1)
    workingday: int = Field(ge=0, le=1)
    weather: int = Field(ge=0, le=3)
    temp: float
    feel_temp: float
    humidity: float
    windspeed: float

    @model_validator(mode="after")
    def check_day_type(self) -> Self:
        if self.holiday and self.workingday:
            raise ValueError("holiday and workingday cannot both be 1")
        return self


class PredictionResult(BaseModel):
    request_id: str
    model_id: str
    predicted_count: float

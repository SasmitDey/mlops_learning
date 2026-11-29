from pydantic import BaseModel, Field


class BikeFeatures(BaseModel):
    hour: int = Field(ge=0, le=23)
    weekday: int = Field(ge=0, le=6)
    is_weekend: int = Field(ge=0, le=1)
    holiday: int = Field(ge=0, le=1)
    temperature: float = Field(ge=-40, le=50)
    humidity: float = Field(ge=0, le=100)
    wind_speed: float = Field(ge=0, le=50)
    visibility: float = Field(ge=0, le=2000)
    dew_point: float = Field(ge=-60, le=40)
    solar_radiation: float = Field(ge=0, le=5)
    rainfall: float = Field(ge=0, le=200)
    snowfall: float = Field(ge=0, le=100)


class Prediction(BaseModel):
    predicted_rentals: float
    model_version: str

from pydantic import BaseModel, ConfigDict, Field


class HouseFeatures(BaseModel):
    """Validated input features for one California Housing record."""

    model_config = ConfigDict(extra="forbid")

    MedInc: float = Field(gt=0, le=20)
    HouseAge: float = Field(ge=0, le=100)
    AveRooms: float = Field(gt=0, le=500)
    AveBedrms: float = Field(gt=0, le=100)
    Population: float = Field(gt=0, le=100000)
    AveOccup: float = Field(gt=0, le=1000)
    Latitude: float = Field(ge=32.0, le=42.5)
    Longitude: float = Field(ge=-125.0, le=-114.0)


class BatchPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[HouseFeatures] = Field(min_length=1, max_length=50)

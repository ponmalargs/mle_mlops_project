from contextlib import asynccontextmanager

import mlflow
import pandas as pd
from fastapi import FastAPI
from mlflow import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

from src.config import MLFLOW_TRACKING_URI, MODEL_ALIAS, MODEL_NAME
from src.preprocess import prepare_features

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup, not on every request."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    state["model"] = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{mv.version}")
    state["version"] = str(mv.version)
    print(f"Loaded {MODEL_NAME} v{mv.version} (@{MODEL_ALIAS})")
    yield
    state.clear()


app = FastAPI(
    title="Green Taxi Ride Duration API",
    description=(
        "Predicts trip duration in minutes. Historical replay only: "
        "`trip_distance` is the taximeter distance measured during the trip, "
        "so this is not a pickup-time estimate."
    ),
    lifespan=lifespan,
)


class Trip(BaseModel):
    PULocationID: int = Field(ge=1, le=265, examples=[74], description="Pickup TLC zone ID")
    DOLocationID: int = Field(ge=1, le=265, examples=[75], description="Dropoff TLC zone ID")
    trip_distance: float = Field(gt=0, le=100, examples=[1.5], description="Taximeter miles")


class Prediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    duration_minutes: float
    model_version: str


@app.get("/health")
def health():
    return {"status": "ok", "model_version": state.get("version")}


@app.post("/predict", response_model=Prediction)
def predict(trip: Trip) -> Prediction:
    X = prepare_features(pd.DataFrame([trip.model_dump()]))
    y = state["model"].predict(X.to_dict(orient="records"))[0]
    return Prediction(duration_minutes=round(float(y), 2), model_version=state["version"])
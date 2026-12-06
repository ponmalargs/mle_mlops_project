from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

from src.config import DATA_DIR

FEATURES = ["PULocationID", "DOLocationID", "trip_distance"]
CATEGORICAL = ["PULocationID", "DOLocationID"]
TARGET = "duration"
BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"


def data_path(year: int, month: int, color: str = "green", data_dir: Path = DATA_DIR) -> Path:
    return data_dir / f"{color}_tripdata_{year}-{month:02d}.parquet"


def download_data(year: int, month: int, color: str = "green") -> Path:
    path = data_path(year, month, color)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urlretrieve(f"{BASE_URL}/{path.name}", path)
    return path

def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select model inputs and cast zone IDs to categories (used in training AND serving)."""
    X = df[FEATURES].copy()
    X[CATEGORICAL] = X[CATEGORICAL].astype(str)
    return X

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Compute duration, drop outliers, and cast zone IDs to categories."""
    df = df.copy()  # don't mutate the caller's DataFrame
    df[TARGET] = (
        df["lpep_dropoff_datetime"] - df["lpep_pickup_datetime"]
    ).dt.total_seconds() / 60
    mask = df[TARGET].between(1, 60) & df["trip_distance"].between(0.1, 100)
    df = df.loc[mask]
    out = prepare_features(df)
    out[TARGET] = df[TARGET]
    return out
"""Project-wide settings shared by training and serving."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# MLflow
EXPERIMENT_NAME = "green-taxi-monitoring"
MODEL_NAME = "green-taxi-ride-duration"
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "production")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")

# Local artifacts
MODEL_PATH = Path("models/pipeline.skops")
METRICS_PATH = Path("metrics.json")

# Directories
DATA_DIR = Path("data")                              # raw TLC parquet files (DVC-tracked)
MODEL_DIR = Path("models")                           # trained pipeline (DVC-tracked)
MONITORING_DATA_DIR = Path("monitoring/data")        # logged prediction batches
REPORT_DIR = Path("monitoring/reports")              # Evidently reports
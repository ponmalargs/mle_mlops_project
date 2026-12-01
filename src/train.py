import argparse

from pathlib import Path

import json
import yaml

import mlflow
import pandas as pd
import skops.io as sio
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline

from src.preprocess import FEATURES, TARGET, download_data, preprocess
from src.config import EXPERIMENT_NAME, METRICS_PATH, MLFLOW_TRACKING_URI, MODEL_ALIAS, MODEL_NAME, MODEL_PATH

# EXPERIMENT = "green-taxi-monitoring"
# MODEL_NAME = "green-taxi-ride-duration"
# MODEL_PATH = Path("models/pipeline.skops")


def split(df: pd.DataFrame, test_size=0.2, random_state=42):
    return train_test_split(df[FEATURES], df[TARGET], test_size=test_size, random_state=random_state)


def train(X: pd.DataFrame, y: pd.Series) -> Pipeline:
    pipeline = make_pipeline(DictVectorizer(), LinearRegression())
    pipeline.fit(X.to_dict(orient="records"), y)
    return pipeline


def evaluate(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> float:
    return root_mean_squared_error(y, pipeline.predict(X.to_dict(orient="records")))

#helper that reads data hash from dvc file if it exists, otherwise returns "untracked"
def data_version(path: Path) -> str:
    dvc_file = path.with_name(path.name + ".dvc")
    if not dvc_file.exists():
        return "untracked"
    return yaml.safe_load(dvc_file.read_text())["outs"][0]["md5"]

def register(model_info, run_id: str) -> str:
    client = MlflowClient()
    try:
        client.create_registered_model(MODEL_NAME, tags={"framework": "scikit-learn"})
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    mv = client.create_model_version(
        name=MODEL_NAME, source=model_info.model_uri,
        model_id=model_info.model_id, run_id=run_id,
    )
    client.set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, mv.version)
    return mv.version


def main(year: int, month: int, color: str = "green") -> float:
    
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    #df = preprocess(pd.read_parquet(download_data(year, month, color)))
    path = download_data(year, month, color)
    df = preprocess(pd.read_parquet(path))

    X_train, X_test, y_train, y_test = split(df)

    with mlflow.start_run() as run:
        mlflow.set_tags({"model": "linear regression", "dataset": f"{color}-taxi",
                         "year": year, "month": month})
        mlflow.log_params({"features": FEATURES, "target": TARGET,
                           "test_size": 0.2, "random_state": 42, "n_rows": len(df)})

        pipeline = train(X_train, y_train)
        rmse = evaluate(pipeline, X_test, y_test)
        mlflow.log_metric("rmse", rmse)

        mlflow.set_tag("data_md5", data_version(path))
        METRICS_PATH.write_text(json.dumps({"rmse": rmse}, indent=2))

        MODEL_PATH.parent.mkdir(exist_ok=True)
        sio.dump(pipeline, MODEL_PATH)  # predictable local artifact
        model_info = mlflow.sklearn.log_model(pipeline, name="mlflow-model",
                                              serialization_format="skops")
        version = register(model_info, run.info.run_id)

    print(f"RMSE={rmse:.4f}  registered {MODEL_NAME} v{version} @production")
    return rmse


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--month", type=int, default=1)
    p.add_argument("--color", default="green")
    a = p.parse_args()
    main(a.year, a.month, a.color)
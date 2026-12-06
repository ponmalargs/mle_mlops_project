"""Compare a current batch of predictions with a reference batch using Evidently,
then publish the results to the Prometheus Pushgateway.

Drift methods:
- Numerical columns (trip_distance, prediction): Wasserstein distance (normed)
- Categorical columns (PULocationID, DOLocationID): Jensen-Shannon distance
Both are distances: 0 = identical, higher = more drift.

The categorical threshold is 0.3 because two samples of 1,000 trips from the
SAME month already score ~0.2 on the zone columns (measured noise floor).
"""
import argparse
import json

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway
from sklearn.metrics import root_mean_squared_error

from src.config import MONITORING_DATA_DIR, REPORT_DIR

CATEGORICAL = ["PULocationID", "DOLocationID"]
NUMERICAL = ["trip_distance", "prediction"]
COLUMNS = CATEGORICAL + NUMERICAL

NUM_METHOD, NUM_THRESHOLD = "wasserstein", 0.1      # drift if distance >= 0.1
CAT_METHOD, CAT_THRESHOLD = "jensenshannon", 0.3    # above the ~0.2 noise floor at n=1000

DEFINITION = DataDefinition(numerical_columns=NUMERICAL, categorical_columns=CATEGORICAL)


def load(period: str) -> pd.DataFrame:
    """Load a saved prediction batch, e.g. period='2024-02'."""
    df = pd.read_parquet(MONITORING_DATA_DIR / f"predictions_{period}.parquet")
    df[CATEGORICAL] = df[CATEGORICAL].astype(str)   # zones are categories, as in training
    return df


def run_drift(reference: pd.DataFrame, current: pd.DataFrame):
    """Run Evidently's drift preset with explicit methods and thresholds."""
    report = Report([
        DataDriftPreset(
            num_method=NUM_METHOD, num_threshold=NUM_THRESHOLD,
            cat_method=CAT_METHOD, cat_threshold=CAT_THRESHOLD,
        )
    ])
    return report.run(
        Dataset.from_pandas(current[COLUMNS], data_definition=DEFINITION),
        Dataset.from_pandas(reference[COLUMNS], data_definition=DEFINITION),
    )


def summarize(result) -> dict:
    """Pull the drift numbers out of Evidently's result."""
    summary = {"drifted_columns": None, "drift_share": None, "column_scores": {}}
    for metric in result.dict()["metrics"]:
        name, value = metric.get("metric_name", ""), metric.get("value")
        if name.startswith("DriftedColumnsCount"):
            summary["drifted_columns"] = int(value["count"])
            summary["drift_share"] = float(value["share"])
        elif name.startswith("ValueDrift(column="):
            column = name.split("column=")[1].split(",")[0].rstrip(")")
            summary["column_scores"][column] = float(value)
    return summary


def drifted(column: str, score: float) -> bool:
    """Apply the same threshold rule as Evidently, for a readable summary."""
    threshold = NUM_THRESHOLD if column in NUMERICAL else CAT_THRESHOLD
    return score >= threshold


def publish(summary: dict, gateway: str) -> None:
    """Push drift and quality metrics to the Prometheus Pushgateway."""
    registry = CollectorRegistry()

    Gauge("taxi_drift_share", "Share of drifted columns",
          registry=registry).set(summary["drift_share"])
    Gauge("taxi_drifted_columns", "Number of drifted columns",
          registry=registry).set(summary["drifted_columns"])

    scores = Gauge("taxi_column_drift_score", "Drift score per column (distance)",
                   ["column"], registry=registry)
    thresholds = Gauge("taxi_column_drift_threshold", "Drift threshold per column",
                       ["column"], registry=registry)
    for column, score in summary["column_scores"].items():
        scores.labels(column=column).set(score)
        thresholds.labels(column=column).set(
            NUM_THRESHOLD if column in NUMERICAL else CAT_THRESHOLD
        )

    rmse = Gauge("taxi_rmse_minutes", "RMSE of logged predictions vs actual duration",
                 ["dataset"], registry=registry)
    rmse.labels(dataset="reference").set(summary["rmse_reference"])
    rmse.labels(dataset="current").set(summary["rmse_current"])

    push_to_gateway(
        gateway,
        job="taxi-monitoring",
        grouping_key={"reference": summary["reference"], "current": summary["current"]},
        registry=registry,
    )
    print(f"Pushed metrics to {gateway}")


def main(reference_period: str, current_period: str, gateway: str | None) -> dict:
    reference, current = load(reference_period), load(current_period)

    result = run_drift(reference, current)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    name = f"drift_{reference_period}_vs_{current_period}"
    html_path = REPORT_DIR / f"{name}.html"
    result.save_html(str(html_path))

    summary = summarize(result)
    summary["column_drift_detected"] = {
        col: drifted(col, score) for col, score in summary["column_scores"].items()
    }
    summary["methods"] = {
        "numerical": f"{NUM_METHOD} (drift if >= {NUM_THRESHOLD})",
        "categorical": f"{CAT_METHOD} (drift if >= {CAT_THRESHOLD})",
    }
    summary["rmse_reference"] = root_mean_squared_error(reference["duration"], reference["prediction"])
    summary["rmse_current"] = root_mean_squared_error(current["duration"], current["prediction"])
    summary["reference"], summary["current"] = reference_period, current_period

    (REPORT_DIR / f"{name}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Report saved to {html_path}")

    if gateway:
        publish(summary, gateway)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reference", default="2024-01")
    p.add_argument("--current", default="2024-02")
    p.add_argument("--gateway", default="localhost:9091",
                   help="Pushgateway address; use '' to skip publishing")
    a = p.parse_args()
    main(a.reference, a.current, a.gateway or None)
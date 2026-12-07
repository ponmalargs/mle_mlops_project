# Green Taxi Ride Duration — MLOps Project

![Train workflow](https://github.com/ponmalargs/mle_mlops_project/actions/workflows/train.yaml/badge.svg)

An end-to-end MLOps workflow around a small model that predicts the duration of NYC Green Taxi trips. The focus is not the model itself but the path around it: reproducible training, versioned data, tracked experiments, automated retraining, a served API, and monitoring of both the service and the model.

| Capability | Tooling |
|---|---|
| Reusable training code | Python package in `src/`, run with `uv` |
| Data and model versioning | DVC, with DagsHub as remote storage |
| Experiment tracking and model registry | MLflow, hosted on DagsHub |
| Automated retraining | GitHub Actions |
| Model serving | FastAPI + Uvicorn |
| Service monitoring | Prometheus + Grafana |
| Model and data monitoring | Evidently, published to Grafana via the Prometheus Pushgateway |

> **Scope: historical replay.** The model uses `trip_distance`, which the [TLC data dictionary](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_green.pdf) defines as the distance measured by the taximeter *during* the trip. It is not an estimate available at pickup, so this API replays completed trips rather than predicting durations before a ride starts.

---

## Contents

1. [Architecture](#architecture)
2. [Repository structure](#repository-structure)
3. [Model](#model)
4. [Setup](#setup)
5. [Training](#training)
6. [Data versioning with DVC](#data-versioning-with-dvc)
7. [Experiment tracking with MLflow](#experiment-tracking-with-mlflow)
8. [Automated retraining with GitHub Actions](#automated-retraining-with-github-actions)
9. [Serving the model](#serving-the-model)
10. [Monitoring](#monitoring)
11. [Results](#results)
12. [Design decisions](#design-decisions)
13. [Troubleshooting](#troubleshooting)
14. [Possible extensions](#possible-extensions)

---

## Architecture

```mermaid
flowchart LR
    TLC[NYC TLC<br/>parquet files] -->|dvc add / push| DVC[(DagsHub<br/>DVC storage)]
    DVC -->|dvc repro --pull| TRAIN[dvc repro<br/>src/train.py]
    GHA[GitHub Actions] -->|on push / manual| TRAIN
    TRAIN -->|params, metrics, model| MLF[(DagsHub MLflow<br/>registry @production)]
    MLF -->|load @production<br/>at startup| API[FastAPI<br/>src/api.py]
    SIM[src/simulate_traffic.py] -->|POST /predict| API
    API -->|GET /metrics| PROM[Prometheus]
    SIM -->|saved predictions| MON[src/monitor.py<br/>Evidently]
    MON -->|push drift + RMSE| PGW[Pushgateway]
    PGW --> PROM
    PROM --> GRAF[Grafana dashboard]
```

**How a change flows through the system:**

1. Code or data changes are pushed to GitHub.
2. GitHub Actions runs `dvc repro --pull`, which downloads only the data the training stage needs (the month set in `params.yaml`), retrains, logs the run to MLflow and moves the `production` alias to the new model version.
3. The API loads whichever version holds `production` when it starts.
4. Prometheus scrapes the API every 5 seconds; Grafana shows request rate, errors, latency and prediction distributions.
5. Batches of predictions are compared with a reference batch using Evidently. Drift scores and RMSE are pushed to Prometheus and shown on the same dashboard.

---

## Repository structure

```text
.
├── .github/workflows/
│   └── train.yaml                  # CI: pull data, retrain, log to MLflow
├── data/
│   ├── green_tripdata_2024-01.parquet.dvc   # training data (pointer; file in DVC storage)
│   └── green_tripdata_2024-02.parquet.dvc   # monitoring data (pointer)
├── models/                         # pipeline.skops, tracked as a DVC output
├── monitoring/
│   ├── prometheus.yml              # scrape config: API + Pushgateway
│   ├── grafana/provisioning/
│   │   ├── datasources/prometheus.yml   # Prometheus data source (uid: prometheus)
│   │   └── dashboards/
│   │       ├── dashboards.yml      # tells Grafana to load dashboard JSON files
│   │       └── taxi-api.json       # the dashboard
│   ├── data/                       # generated prediction batches (git-ignored)
│   └── reports/                    # Evidently HTML + JSON reports
├── src/
│   ├── config.py                   # names, paths, tracking URI (single source of settings)
│   ├── preprocess.py               # download, duration, outlier filter, feature prep
│   ├── train.py                    # split, train, evaluate, log, register
│   ├── api.py                      # FastAPI service with Prometheus metrics
│   ├── simulate_traffic.py         # sends real trips to the API, saves predictions
│   └── monitor.py                  # Evidently drift report + push to Pushgateway
├── 01-train-ml-model.ipynb         # original baseline notebook
├── project-description.md          # assignment brief
├── README_template.md              # original course template README
├── solution/                       # Iris reference solution (from the template)
├── docker-compose.yml              # Prometheus, Pushgateway, Grafana
├── dvc.yaml / dvc.lock             # training pipeline and its locked hashes
├── params.yaml                     # training data settings: color, year, month
├── metrics.json                    # latest RMSE (read by `dvc metrics show`)
├── pyproject.toml / uv.lock        # locked dependencies
└── .python-version                 # Python 3.13
```

---

## Model

| Item | Value |
|---|---|
| Data | NYC Green Taxi trips, January 2024 |
| Target | `duration` in minutes (dropoff − pickup) |
| Features | `PULocationID`, `DOLocationID` (as categories), `trip_distance` |
| Filters | 1–60 minutes, 0.1–100 miles |
| Pipeline | `DictVectorizer` (one-hot zones) → `LinearRegression` |
| Split | 80 / 20, `random_state=42` |
| Test RMSE | **5.07 minutes** |

Zone IDs are cast to strings so `DictVectorizer` one-hot encodes them, one column per zone. The same `prepare_features()` function is used in training and in the API to prevent training/serving skew.

---

## Setup

**Prerequisites:** [uv](https://docs.astral.sh/uv/), Git, [Docker Desktop](https://www.docker.com/products/docker-desktop/), and a [DagsHub](https://dagshub.com) repository connected to this GitHub repository.

```bash
git clone https://github.com/ponmalargs/mle_mlops_project.git
cd mle_mlops_project
uv sync
```

### Credentials

The same DagsHub username and access token are used for DVC and MLflow. Create a token at DagsHub → Settings → Tokens.

**Local MLflow login** — create `.env` in the repository root (it is git-ignored):

```bash
MLFLOW_TRACKING_URI=https://dagshub.com/ponmalargs/mle_mlops_project.mlflow
MLFLOW_TRACKING_USERNAME=ponmalargs
MLFLOW_TRACKING_PASSWORD=<dagshub-token>
```

Use `KEY=value` with no spaces and no quotes. Without `.env`, MLflow falls back to a local `sqlite:///mlflow.db`.

**Local DVC login** — stored in the git-ignored `.dvc/config.local`:

```bash
uv run dvc remote modify dagshub --local auth basic
uv run dvc remote modify dagshub --local user ponmalargs
uv run dvc remote modify dagshub --local password <dagshub-token>
```

**CI login** — add two repository secrets in GitHub (Settings → Secrets and variables → Actions): `DAGSHUB_USER` and `DAGSHUB_TOKEN`.

### Get the data and model

```bash
uv run dvc pull
```

---

## Training

Run the full pipeline (recommended):

```bash
uv run dvc repro            # retrains only if data or code changed
uv run dvc metrics show     # prints the RMSE from metrics.json
```

`dvc repro` trains on the month set in `params.yaml` (see [Data versioning with DVC](#data-versioning-with-dvc)).

Or run the training script directly, bypassing DVC:

```bash
uv run python -m src.train --year 2024 --month 1
```

Each run:

1. Loads and preprocesses the data.
2. Trains the pipeline and evaluates RMSE on the 20 % test split.
3. Logs parameters, the RMSE metric, tags (including the data's DVC hash `data_md5`) and the model to MLflow.
4. Registers a new version of `green-taxi-ride-duration` and points the `production` alias at it.
5. Saves `models/pipeline.skops` and `metrics.json`.

---

## Data versioning with DVC

Which month the model is trained on is set in one place, `params.yaml`:

```yaml
data:
  color: green
  year: 2024
  month: "01"     # string with leading zero, to match the file name
```

`dvc.yaml` defines one stage and reads those values with `${...}` (DVC loads `params.yaml` automatically):

```yaml
stages:
  train:
    cmd: >-
      uv run python -m src.train
      --year ${data.year} --month ${data.month} --color ${data.color}
    deps:
      - data/${data.color}_tripdata_${data.year}-${data.month}.parquet
      - src/config.py
      - src/preprocess.py
      - src/train.py
    params:
      - data.color
      - data.year
      - data.month
    outs:
      - models/pipeline.skops
    metrics:
      - metrics.json:
          cache: false
```

`dvc repro` compares the hashes of every dependency and the tracked parameter values with `dvc.lock`, and only retrains when something changed. Git stores the small pointer files (`*.dvc`, `dvc.lock`, `params.yaml`); DagsHub stores the data and model files.

After retraining, upload first, then commit:

```bash
uv run dvc push
git add dvc.lock metrics.json
git commit -m "Retrain model"
git push
```

Useful commands:

| Command | Purpose |
|---|---|
| `uv run dvc status` | What changed since the last run |
| `uv run dvc status --cloud` | Whether DagsHub has everything |
| `uv run dvc repro --force` | Retrain even if nothing changed |
| `uv run dvc params diff` | Parameter changes since the last commit |
| `uv run dvc metrics diff` | RMSE before vs after a change |
| `uv run dvc dag` | Show the pipeline (also checks that `dvc.yaml` is valid) |

### Training on a new month

Example for March 2024:

```bash
# 1. Download and track the new data
uv run python -c "from src.preprocess import download_data; download_data(2024, 3)"
uv run dvc add data/green_tripdata_2024-03.parquet

# 2. Change one line in params.yaml:  month: "03"

# 3. Retrain and compare
uv run dvc repro
uv run dvc params diff
uv run dvc metrics diff

# 4. Save: upload first, then commit
uv run dvc push
git add params.yaml dvc.lock metrics.json data/green_tripdata_2024-03.parquet.dvc data/.gitignore
git commit -m "Retrain on March 2024"
git push
```

The push triggers CI, which retrains on March and moves `production` to the new model. MLflow records `year`, `month` and `data_md5` for each run. When the training month changes, use that month as the reference batch in `src.monitor`, so drift is measured against the data the current model learned from.

### Changing data in general

GitHub never stores the data. When a tracked file changes, `dvc add` writes its new MD5 hash into the `.dvc` pointer, so a data change appears in Git as a one-line change to that pointer. To go back to an older data version, check out the old pointer and run `uv run dvc checkout`.

---

## Experiment tracking with MLflow

Runs are logged to the experiment `green-taxi-monitoring` on DagsHub's hosted MLflow server. Open it from the **Experiments** tab of the DagsHub repository.

| Logged item | Example |
|---|---|
| Params | features, target, test size, random state, number of rows |
| Metric | `rmse` |
| Tags | model type, dataset, year, month, `data_md5` |
| Model | `mlflow-model` (skops format), on the **Logged Models** page |
| Registry | `green-taxi-ride-duration`, alias `production` → latest version |

The `data_md5` tag links each run to the exact DVC version of the training data.

All names (experiment, model, alias) are defined once in `src/config.py`.

---

## Automated retraining with GitHub Actions

`.github/workflows/train.yaml` runs on:

- every push to `main` or `dev` that changes `src/`, `data/*.dvc`, `dvc.yaml`, `params.yaml`, `pyproject.toml`, `uv.lock` or the workflow itself;
- manual runs via **Actions → Train green taxi model → Run workflow**.

Steps:

1. Install uv and Python 3.13, then `uv sync --locked` (fails if `uv.lock` is out of date).
2. Configure DVC credentials from the GitHub secrets.
3. `dvc repro --force --pull` — downloads only the missing dependencies of the training stage (the data file named by `params.yaml`), trains, logs to DagsHub MLflow and moves the `production` alias. No file name is hard-coded in the workflow.
4. `dvc metrics show`.

MLflow credentials are passed as environment variables (`MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`), so every CI run appears in the same MLflow UI as local runs.

---

## Serving the model

Start the API from the repository root:

```bash
uv run uvicorn src.api:app --reload --port 8000
```

On startup it resolves the `production` alias in the MLflow registry and loads that model version once.

| Endpoint | Method | Purpose |
|---|---|---|
| `/predict` | POST | Predict trip duration |
| `/health` | GET | Status and the model version being served |
| `/metrics` | GET | Prometheus metrics |
| `/docs` | GET | Interactive API documentation |

**Example request:**

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"PULocationID": 74, "DOLocationID": 75, "trip_distance": 1.5}'
```

```json
{"duration_minutes": 9.81, "model_version": "3"}
```

**Input validation:** zones must be 1–265 and `trip_distance` must be greater than 0 and at most 100. Invalid input returns HTTP 422 with a clear message:

```json
{"detail":[{"type":"greater_than","loc":["body","trip_distance"],"msg":"Input should be greater than 0","input":-1,"ctx":{"gt":0.0}}]}
```

A new model goes live when the API restarts. `/health` shows which version is being served.

---

## Monitoring

### Start the monitoring stack

With the API running:

```bash
docker compose up -d
```

| Service | URL | Login |
|---|---|---|
| Prometheus | http://localhost:9090 | — |
| Pushgateway | http://localhost:9091 | — |
| Grafana | http://localhost:3002 | admin / admin (local only) |

The Grafana data source and dashboard are provisioned from `monitoring/grafana/provisioning/`, so they appear automatically on a fresh start.

### Service metrics (Prometheus)

`prometheus-fastapi-instrumentator` adds middleware that records every request. The API also exposes model-level metrics:

| Metric | Type | Meaning |
|---|---|---|
| `http_requests_total` | Counter | Requests by handler, method and status class |
| `http_request_duration_seconds` | Histogram | Response time |
| `taxi_model_info` | Info | Name, version and alias of the served model |
| `taxi_predicted_duration_minutes` | Histogram | Distribution of predictions |
| `taxi_input_trip_distance_miles` | Histogram | Distribution of the `trip_distance` input |

The histograms are live sanity signals (for example, sudden shifts after a deployment). Statistical drift detection is done with Evidently.

### Generate traffic

`src/simulate_traffic.py` samples real trips from a month of TLC data, sends them to `/predict`, and saves features, predictions and actual durations to `monitoring/data/`:

```bash
uv run python -m src.simulate_traffic --month 1 --n 1000            # reference batch
uv run python -m src.simulate_traffic --month 2 --n 1000            # current batch
```

Options: `--year`, `--month`, `--n`, `--delay`, `--url`, `--seed` (sampling seed) and `--tag` (output file suffix).

### Drift report (Evidently)

```bash
uv run python -m src.monitor --reference 2024-01 --current 2024-02
```

This writes an interactive HTML report and a JSON summary to `monitoring/reports/`, and pushes the results to the Pushgateway. Use `--gateway ''` to skip publishing.

| Columns | Method | Drift if |
|---|---|---|
| `trip_distance`, `prediction` | Wasserstein distance (normed) | ≥ 0.1 |
| `PULocationID`, `DOLocationID` | Jensen–Shannon distance | ≥ 0.3 |

Pushed metrics: `taxi_drift_share`, `taxi_drifted_columns`, `taxi_column_drift_score{column}`, `taxi_column_drift_threshold{column}` and `taxi_rmse_minutes{dataset}`.

### Grafana dashboard

| Section | Panels |
|---|---|
| Service | API up, model version live, requests per second, error share, p95 latency |
| Model outputs | Median predicted duration, median input distance |
| Model monitoring (Evidently) | Drift share, drift score for numerical columns (red ≥ 0.1), drift score for zone columns (red ≥ 0.3), RMSE reference vs current |

The two drift-score panels are split because the methods have different thresholds; one shared threshold would mark half of the columns incorrectly.

---

## Results

### Model quality

| Data | RMSE (minutes) |
|---|---|
| Test split (January, 20 %) | 5.07 |
| January sample, 1,000 trips (seen in training) | 4.75 |
| February sample, 1,000 trips (unseen) | 5.05 |

February RMSE matches the held-out test RMSE, so performance did not degrade on new data.

### Drift: January vs February 2024

To tell real drift from sampling noise, a second January sample (different seed) was compared with the first. That gives the **noise floor**: the score two samples of the same data reach by chance.

| Column | Method | Jan vs Jan (noise floor) | Jan vs Feb | Threshold | Drift |
|---|---|---|---|---|---|
| `trip_distance` | Wasserstein | 0.052 | 0.084 | 0.1 | No |
| `prediction` | Wasserstein | 0.058 | 0.083 | 0.1 | No |
| `PULocationID` | Jensen–Shannon | 0.176 | 0.165 | 0.3 | No |
| `DOLocationID` | Jensen–Shannon | 0.213 | 0.233 | 0.3 | No |

**Interpretation:**

- With Evidently's default categorical threshold (0.1), both zone columns were flagged, which marked the whole dataset as drifted (2 of 4 columns). The January-vs-January comparison produced the same zone scores, so those flags were **sampling noise**: up to 265 zones spread over 1,000 trips gives unstable zone shares.
- The categorical threshold was therefore raised to **0.3**, above the measured noise floor of about 0.2.
- The numerical columns are slightly above their own noise floor (0.08 vs 0.05) but below the 0.1 threshold. This may be a small real shift, but it does not affect performance.
- **Conclusion:** no meaningful drift between January and February 2024, and the model remains fit for February.

### Evidence

Add screenshots to `docs/images/` and reference them here:

- `docs/images/github-actions.png` — green training workflow run
- `docs/images/mlflow-runs.png` — runs and registered model in DagsHub MLflow
- `docs/images/api-docs.png` — successful `/predict` call in `/docs`
- `docs/images/grafana-dashboard.png` — full monitoring dashboard
- `monitoring/reports/drift_2024-01_vs_2024-02.html` — Evidently report

---

## Design decisions

| Decision | Reason |
|---|---|
| `prepare_features()` shared by training and API | Prevents training/serving skew (integer zone IDs would silently change predictions) |
| Training data settings in `params.yaml` | One place to choose the training month; DVC tracks the values and CI follows them automatically |
| `dvc repro --pull` in CI | Downloads only what the training stage needs instead of every tracked file |
| Settings in `src/config.py` | One place for names, paths and the tracking URI; environment variables override per environment |
| DagsHub for DVC and MLflow | One account, persistent runs from CI, no self-hosted servers |
| `production` alias in the registry | The API always serves the latest promoted model without code changes |
| Model loaded once at startup | Fast predictions; deployment = restart, visible through `/health` |
| Pydantic request schema | Invalid input gets a 422 instead of a meaningless prediction |
| Pushgateway for drift metrics | `monitor.py` is a batch job; Prometheus can only scrape long-running services |
| Thresholds based on a measured noise floor | Avoids false drift alarms on high-cardinality categorical features |
| Grafana provisioning from files | Data source and dashboard are reproducible from the repository |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| MLflow `404 != 200` with empty response body | Login missing or wrong URL. Check `MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD` in `.env`; the URL is the DVC remote URL with `.mlflow` instead of `.dvc`. |
| `Failed to parse environment file .env` | Use `KEY=value`, not `KEY: value`. |
| `dvc repro` does nothing | No dependency or parameter changed. Use `--force`. |
| `dvc.yaml validation failed` | Usually indentation: `stages:` must start at column 0, `train:` indented under it. Check with `uv run dvc dag`. |
| `uv sync --locked` fails in CI | Run `uv lock` locally and commit `uv.lock`. |
| `/metrics` returns Not Found | `Instrumentator().instrument(app).expose(app)` must be at module level after `app = FastAPI(...)`; restart the API and check port 8000 is not held by an old process. |
| Prometheus target DOWN | Start the API on port 8000; check `docker compose logs prometheus`. |
| Grafana login fails | Credentials only apply on first start. Run `docker compose exec grafana grafana cli admin reset-admin-password admin`, or `docker compose down -v`. |
| Panels show No data after a restart | Prometheus and Pushgateway start empty. Re-run `src.monitor` and `src.simulate_traffic`, and set the time range to the last 15 minutes. |
| Bar gauge shows each value twice | Set the query type to **Instant**. |

---

## Possible extensions

- **Drift-triggered retraining:** trigger the GitHub Actions workflow when `taxi_drift_share` crosses its threshold.
- **Alerting:** Grafana or Prometheus alerts on API errors, latency and drift.
- **Containerised API:** run the API in Docker alongside the monitoring stack.
- **Tests:** smoke tests for `/predict` and the training entry point in CI.
- **Better model:** add pickup time features or a tree-based model, tracked as new MLflow runs.

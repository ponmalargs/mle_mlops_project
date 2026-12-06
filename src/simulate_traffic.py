"""Send real taxi trips to the API to generate monitoring data."""
import argparse
import time
from pathlib import Path

import httpx
import pandas as pd
from src.config import  MONITORING_DATA_DIR

from src.preprocess import download_data, preprocess

OUT_DIR = MONITORING_DATA_DIR


def main(year: int, month: int, n: int, delay: float, url: str, seed: int, tag: str) -> None:
    df = preprocess(pd.read_parquet(download_data(year, month)))
    sample = df.sample(n=min(n, len(df)), random_state=seed)

    rows = []
    with httpx.Client(base_url=url, timeout=10) as client:
        for i, rec in enumerate(sample.to_dict(orient="records"), start=1):
            payload = {
                "PULocationID": int(rec["PULocationID"]),
                "DOLocationID": int(rec["DOLocationID"]),
                "trip_distance": float(rec["trip_distance"]),
            }
            response = client.post("/predict", json=payload)
            response.raise_for_status()
            body = response.json()
            rows.append({
                **payload,
                "duration": rec["duration"],            # real duration, known afterwards
                "prediction": body["duration_minutes"],
                "model_version": body["model_version"],
            })
            if i % 100 == 0:
                print(f"{i}/{len(sample)} requests sent")
            time.sleep(delay)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"predictions_{year}-{month:02d}{tag}.parquet"
    pd.DataFrame(rows).to_parquet(out, index=False)
    print(f"Saved {len(rows)} predictions to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--month", type=int, default=2)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--delay", type=float, default=0.05)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", default="", help="suffix for the output file, e.g. _b")
    a = p.parse_args()
    main(a.year, a.month, a.n, a.delay, a.url, a.seed, a.tag)
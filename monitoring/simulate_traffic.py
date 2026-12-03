"""Replay a CSV of bike data against the running API's /predict endpoint.

Usage (from the project root):
    python src/monitoring/simulate_traffic.py data/live_normal.csv
    python src/monitoring/simulate_traffic.py data/live_shifted.csv --delay 0.05

The API logs every request into logs/predictions.jsonl. This script prints the MAE
against the real rentals at the end and writes no files.
"""

import argparse
import csv
import time

import httpx

INT_COLUMNS = ["hour", "weekday", "is_weekend", "holiday"]
FLOAT_COLUMNS = [
    "temperature",
    "humidity",
    "wind_speed",
    "visibility",
    "dew_point",
    "solar_radiation",
    "rainfall",
    "snowfall",
]


def row_to_payload(record):
    """Keep only the 12 columns the API accepts. datetime and rentals are left out."""
    payload = {name: int(float(record[name])) for name in INT_COLUMNS}
    payload.update({name: float(record[name]) for name in FLOAT_COLUMNS})
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("csv_path", help="CSV to replay, for example data/live_normal.csv")
    parser.add_argument("--url", default="http://localhost:8000", help="API address")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds to wait between rows")
    parser.add_argument("--limit", type=int, default=None, help="send only the first N rows")
    args = parser.parse_args()

    sent = 0
    failed = 0
    abs_error_total = 0.0

    with (
        open(args.csv_path, newline="", encoding="utf-8") as src,
        httpx.Client(base_url=args.url, timeout=10.0) as client,
    ):
        for i, record in enumerate(csv.DictReader(src)):
            if args.limit is not None and i >= args.limit:
                break

            actual = float(record["rentals"])
            try:
                response = client.post("/predict", json=row_to_payload(record))
            except httpx.HTTPError as e:
                failed += 1
                print(f"row {i}: request failed: {e}")
                continue

            if response.status_code != 200:
                failed += 1
                print(f"row {i}: HTTP {response.status_code}: {response.text[:150]}")
                continue

            predicted = response.json()["predicted_rentals"]
            abs_error_total += abs(predicted - actual)
            sent += 1

            if sent % 200 == 0:
                print(f"{sent} rows sent")
            if args.delay:
                time.sleep(args.delay)

    print(f"\nDone. {sent} rows sent, {failed} failed.")
    if sent:
        print(f"MAE against the real rentals: {abs_error_total / sent:.2f}")


if __name__ == "__main__":
    main()

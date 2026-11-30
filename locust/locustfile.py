import csv
import itertools
from pathlib import Path

from locust import HttpUser, between, task

# data/live_normal.csv, found relative to this file so the working directory does not matter
CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "live_normal.csv"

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


def load_rows(path):
    """Read the CSV and keep only the 12 columns the API expects."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for record in csv.DictReader(f):
            row = {name: int(float(record[name])) for name in INT_COLUMNS}
            row.update({name: float(record[name]) for name in FLOAT_COLUMNS})
            rows.append(row)
    return rows


# Loaded once, shared by all simulated users. cycle() starts over at the end of the file.
ROWS = itertools.cycle(load_rows(CSV_PATH))


class BikeUser(HttpUser):
    wait_time = between(0.5, 1.5)

    @task(10)
    def predict(self):
        payload = next(ROWS)
        with self.client.post("/predict", json=payload, catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"{response.status_code}: {response.text[:200]}")

    @task(1)
    def health(self):
        self.client.get("/health")

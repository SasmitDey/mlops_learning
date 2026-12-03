"""Compare the data the API received with the data the model was trained on.

Usage (from the project root):
    python src/monitoring/drift.py logs/predictions_normal.jsonl --out reports/drift_normal.html
    python src/monitoring/drift.py logs/predictions_shifted.jsonl --out reports/drift_shifted.html
"""

import argparse
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

FEATURES = [
    "hour",
    "weekday",
    "is_weekend",
    "holiday",
    "temperature",
    "humidity",
    "wind_speed",
    "visibility",
    "dew_point",
    "solar_radiation",
    "rainfall",
    "snowfall",
]
CATEGORICAL = ["weekday", "is_weekend", "holiday"]
NUMERICAL = [name for name in FEATURES if name not in CATEGORICAL]


def make_dataset(df):
    definition = DataDefinition(numerical_columns=NUMERICAL, categorical_columns=CATEGORICAL)
    return Dataset.from_pandas(df[FEATURES], data_definition=definition)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("log_path", help="request log written by the API (JSON Lines)")
    parser.add_argument("--reference", default="data/train_split.csv", help="training data")
    parser.add_argument("--out", default="reports/drift.html", help="where to save the report")
    args = parser.parse_args()

    reference = pd.read_csv(args.reference)
    current = pd.read_json(args.log_path, lines=True)

    report = Report([DataDriftPreset()])
    # Evidently's order is current data first, reference (training) data second.
    result = report.run(make_dataset(current), make_dataset(reference))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.save_html(str(out_path))

    scores = []
    for metric in result.dict()["metrics"][1:]:
        column = metric["metric_name"].split("column=")[1].split(",")[0]
        scores.append((column, metric["value"]))
    for column, score in sorted(scores, key=lambda item: item[1], reverse=True):
        print(f"  {column:<16} {score:.3f}")

    summary = result.dict()["metrics"][0]["value"]  # first metric: drifted-columns count
    drifted = int(summary["count"])
    print(f"Rows compared: {len(current)} logged requests vs {len(reference)} training rows")
    print(f"Drifted columns: {drifted} of {len(FEATURES)} ({summary['share']:.0%})")
    print(f"Dataset drift detected: {summary['share'] >= 0.5}")
    print(f"Report saved to {out_path}")


if __name__ == "__main__":
    main()

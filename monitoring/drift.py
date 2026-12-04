"""Compare the data the API received with the data the model was trained on.

Usage (from the project root):
    python monitoring/drift.py logs/predictions_normal.jsonl --out reports/drift_normal.html
    python monitoring/drift.py logs/predictions_shifted.jsonl --out reports/drift_shifted.html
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


def check_drift(log_path, reference_path, out_path, drift_share=0.5):
    """Run the Evidently drift report, save it as HTML and return the numbers."""
    reference = pd.read_csv(reference_path)
    current = pd.read_json(log_path, lines=True)

    report = Report([DataDriftPreset(drift_share=drift_share)])
    # Evidently's order is current data first, reference (training) data second.
    result = report.run(make_dataset(current), make_dataset(reference))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.save_html(str(out_path))

    metrics = result.dict()["metrics"]
    summary = metrics[0]["value"]  # first metric: how many columns drifted
    scores = []
    for metric in metrics[1:]:  # the rest: one drift score per column
        column = metric["metric_name"].split("column=")[1].split(",")[0]
        scores.append((column, metric["value"]))

    return {
        "rows_current": len(current),
        "rows_reference": len(reference),
        "drifted_columns": int(summary["count"]),
        "share": summary["share"],
        "drifted": summary["share"] >= drift_share,
        "scores": sorted(scores, key=lambda item: item[1], reverse=True),
        "report_path": str(out_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("log_path", help="request log written by the API (JSON Lines)")
    parser.add_argument("--reference", default="data/train.csv", help="training data")
    parser.add_argument("--out", default="reports/drift.html", help="where to save the report")
    parser.add_argument("--drift-share", type=float, default=0.5, help="share of columns")
    args = parser.parse_args()

    result = check_drift(args.log_path, args.reference, args.out, args.drift_share)

    for column, score in result["scores"]:
        print(f"  {column:<16} {score:.3f}")
    print(
        f"Rows compared: {result['rows_current']} logged requests "
        f"vs {result['rows_reference']} training rows"
    )
    print(
        f"Drifted columns: {result['drifted_columns']} of {len(FEATURES)} ({result['share']:.0%})"
    )
    print(f"Dataset drift detected: {result['drifted']}")
    print(f"Report saved to {result['report_path']}")


if __name__ == "__main__":
    main()

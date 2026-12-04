"""Daily check: if the live data has drifted from the training data, retrain with DVC.

Run once by hand (from the project root):
    python flows/retrain_flow.py
"""

import os
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # so "monitoring.drift" can be imported from here


@task
def check_for_drift(log_path, reference_path, report_path, drift_share, min_rows):
    """Return the drift numbers, or None if there is too little logged traffic to judge."""
    from monitoring.drift import check_drift

    log_file = ROOT / log_path
    if not log_file.exists():
        print(f"No request log at {log_file}, nothing to check.")
        return None

    with open(log_file, encoding="utf-8") as f:
        rows = sum(1 for line in f if line.strip())
    if rows < min_rows:
        print(f"Only {rows} logged requests (need at least {min_rows}), skipping.")
        return None

    result = check_drift(log_file, ROOT / reference_path, ROOT / report_path, drift_share)
    print(
        f"{result['drifted_columns']} columns drifted ({result['share']:.0%}), "
        f"limit {drift_share:.0%}. Report: {result['report_path']}"
    )
    return result


@task
def run_dvc_repro():
    """Run the DVC pipeline: train, evaluate, and promote the model only if it is better."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    completed = subprocess.run(
        [sys.executable, "-m", "dvc", "repro"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env
    )
    print(completed.stdout)
    if completed.stderr:
        print(completed.stderr)
    completed.check_returncode()  # a failed dvc repro marks this run as failed


@flow(name="retrain-on-drift", log_prints=True)
def retrain_flow(
    log_path="logs/predictions.jsonl",
    reference_path="data/train.csv",
    report_path="reports/drift_latest.html",
    drift_share=0.5,
    min_rows=200,
):
    result = check_for_drift(log_path, reference_path, report_path, drift_share, min_rows)

    if result is None:
        print("Not enough data to decide. Nothing to do.")
        return "skipped"
    if not result["drifted"]:
        print("No drift found. Nothing to do.")
        return "no drift"

    print("Drift found. Running dvc repro.")
    run_dvc_repro()
    return "retrained"

if __name__ == "__main__":
    retrain_flow.serve(
        name="daily-retrain",
        cron="*/5 * * * *"
    )
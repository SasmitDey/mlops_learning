"""Compares the newest registered model with the current "production" model.

Both are scored on the same test data. The "production" alias moves to the
new version only if the new version has a lower MAE. If no model has the
alias yet, the newest version becomes production.
"""

import os

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import mean_absolute_error

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = "bike_rentals_model"
ALIAS = "production"
TARGET = "rentals"


def score(version: str, X_test: pd.DataFrame, y_test: pd.Series) -> float:
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{version}")
    return mean_absolute_error(y_test, model.predict(X_test))


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    if not versions:
        print(f"No registered versions of {MODEL_NAME}. Run train.py first.")
        return
    newest = max(versions, key=lambda v: int(v.version))

    test_df = pd.read_csv("data/test_split.csv")
    X_test = test_df.drop(columns=[TARGET]).astype("float64")
    y_test = test_df[TARGET]

    try:
        current = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    except MlflowException:
        current = None

    if current is None:
        client.set_registered_model_alias(MODEL_NAME, ALIAS, newest.version)
        print(f"No production model yet. Version {newest.version} is now '{ALIAS}'.")
        return

    if current.version == newest.version:
        print(f"Version {newest.version} is already '{ALIAS}'. Nothing to compare.")
        return

    new_mae = score(newest.version, X_test, y_test)
    old_mae = score(current.version, X_test, y_test)
    print(f"Production (v{current.version}) MAE: {old_mae:.2f}")
    print(f"Newest     (v{newest.version}) MAE: {new_mae:.2f}")

    if new_mae < old_mae:
        client.set_registered_model_alias(MODEL_NAME, ALIAS, newest.version)
        print(f"Better. '{ALIAS}' moved to version {newest.version}.")
    else:
        print(f"Not better. '{ALIAS}' stays on version {current.version}.")


if __name__ == "__main__":
    main()

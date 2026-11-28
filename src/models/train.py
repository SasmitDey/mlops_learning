import json

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

with open("params.yaml") as f:
    params = yaml.safe_load(f)

with open("data/train.csv.dvc") as f:
    data_md5 = yaml.safe_load(f)["outs"][0]["md5"]

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("bike_rentals_prediction")

model = LGBMRegressor(**params["train"])

train_file = "data/train_split.csv"
test_file = "data/test_split.csv"

train_data = pd.read_csv(train_file)
test_data = pd.read_csv(test_file)


X_train = train_data.drop(columns=["rentals"]).astype("float64")
y_train = train_data["rentals"]

X_test = test_data.drop(columns=["rentals"]).astype("float64")
y_test = test_data["rentals"]

with mlflow.start_run():
    mlflow.log_params(params["train"])
    mlflow.log_param("data_md5", data_md5)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = root_mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    with open("metrics.json", "w") as f:
        json.dump({"mae": mae, "rmse": rmse, "r2": r2}, f)

    mlflow.log_metrics({"mae": mae, "rmse": rmse, "r2": r2})
    mlflow.sklearn.log_model(
        model,
        input_example=X_test.head(5),
        registered_model_name="bike_rentals_model",
        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
    )

print(f"Mean Absolute Error: {mae}")
print(f"Root Mean Squared Error: {rmse}")
print(f"R-squared: {r2}")

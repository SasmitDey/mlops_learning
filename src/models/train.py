import pandas as pd
import yaml
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

with open("params.yaml") as f:
    params = yaml.safe_load(f)

model = LGBMRegressor(**params["train"])

train_file = "data/train_split.csv"
test_file = "data/test_split.csv"

train_data = pd.read_csv(train_file)
test_data = pd.read_csv(test_file)


X_train = train_data.drop(columns=["rentals"])
y_train = train_data["rentals"]

X_test = test_data.drop(columns=["rentals"])
y_test = test_data["rentals"]

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = root_mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print(f"Mean Absolute Error: {mae}")
print(f"Root Mean Squared Error: {rmse}")
print(f"R-squared: {r2}")

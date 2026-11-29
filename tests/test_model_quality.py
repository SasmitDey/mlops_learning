import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMRegressor
from sklearn.metrics import r2_score

MIN_R2 = 0.8


def make_small_dataset(n=600, seed=0):
    """Made-up hourly data with a clear pattern: commute peaks, and warmer means more rentals."""
    rng = np.random.default_rng(seed)
    hour = rng.integers(0, 24, n)
    temperature = rng.normal(15, 8, n)
    rentals = (
        300
        + 40 * temperature
        + 400 * np.exp(-((hour - 8) ** 2) / 6)
        + 400 * np.exp(-((hour - 18) ** 2) / 6)
        + rng.normal(0, 40, n)
    )
    X = pd.DataFrame({"hour": hour, "temperature": temperature}).astype("float64")
    return X, pd.Series(rentals)


def test_model_with_project_settings_reaches_minimum_r2():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)

    X, y = make_small_dataset()
    split = int(len(X) * 0.8)
    model = LGBMRegressor(**params["train"], verbose=-1)
    model.fit(X.iloc[:split], y.iloc[:split])

    r2 = r2_score(y.iloc[split:], model.predict(X.iloc[split:]))

    assert r2 > MIN_R2, f"R2 {r2:.2f} fell below {MIN_R2}"

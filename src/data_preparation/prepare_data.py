"""Turns the original Seoul file into the three files used in the guide.

Usage:  python prepare_data.py SeoulBikeData.csv

Writes into ./data :
  train.csv         Dec 2017 to Apr 2018, minus one held-out day per week
  live_normal.csv   the held-out days (same weather conditions as training)
  live_shifted.csv  Jul and Aug 2018 (summer and rainy season)
"""

import sys
from pathlib import Path

import pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else "data/SeoulBikeData.csv"
out = Path("data")
out.mkdir(exist_ok=True)

# The original file uses a Latin-1 degree sign, so read it as latin-1.
df = pd.read_csv(src, encoding="latin-1")
assert df.shape[1] == 14, f"expected 14 columns, found {df.shape[1]}"
df.columns = [
    "date",
    "rentals",
    "hour",
    "temperature",
    "humidity",
    "wind_speed",
    "visibility",
    "dew_point",
    "solar_radiation",
    "rainfall",
    "snowfall",
    "season",
    "holiday",
    "functioning_day",
]

# Days when the system was not running have 0 rentals for a reason unrelated
# to weather or time, so they are removed.
df = df[df["functioning_day"] == "Yes"].copy()

day = pd.to_datetime(df["date"], format="%d/%m/%Y")
df["datetime"] = day + pd.to_timedelta(df["hour"], unit="h")
df["weekday"] = day.dt.weekday
df["is_weekend"] = (df["weekday"] >= 5).astype(int)
df["holiday"] = (df["holiday"] == "Holiday").astype(int)

cols = [
    "datetime",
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
    "rentals",
]
df = df[cols].sort_values("datetime").reset_index(drop=True)

early = df[(df["datetime"] >= "2017-12-01") & (df["datetime"] < "2018-05-01")]
day_number = (early["datetime"].dt.normalize() - pd.Timestamp("2017-12-01")).dt.days
held_out = day_number % 7 == 6

early[~held_out].to_csv(out / "train.csv", index=False)
early[held_out].to_csv(out / "live_normal.csv", index=False)
df[(df["datetime"] >= "2018-07-01") & (df["datetime"] < "2018-09-01")].to_csv(
    out / "live_shifted.csv", index=False
)

for name in ["train", "live_normal", "live_shifted"]:
    d = pd.read_csv(out / f"{name}.csv")
    print(
        f"{name}: {len(d)} rows, mean rentals {d['rentals'].mean():.0f}, "
        f"mean temperature {d['temperature'].mean():.1f}"
    )

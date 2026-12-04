"""Helper for the Part 13 demonstration.

python monitoring/demo_data.py split    # live_shifted.csv -> live_july.csv + live_august.csv
python monitoring/demo_data.py append   # add the July rows to data/train.csv
"""

import sys

import pandas as pd

SHIFTED = "data/live_shifted.csv"
JULY = "data/live_july.csv"
AUGUST = "data/live_august.csv"
TRAIN = "data/train.csv"


def split():
    df = pd.read_csv(SHIFTED)
    is_july = df["datetime"].str.startswith("2018-07")
    is_august = df["datetime"].str.startswith("2018-08")
    df[is_july].to_csv(JULY, index=False)
    df[is_august].to_csv(AUGUST, index=False)
    print(f"{is_july.sum()} July rows -> {JULY}")
    print(f"{is_august.sum()} August rows -> {AUGUST}")


def append():
    train = pd.read_csv(TRAIN)
    july = pd.read_csv(JULY)
    if train["datetime"].str.startswith("2018-07").any():
        print("data/train.csv already contains July rows, nothing changed.")
        return
    combined = pd.concat([train, july], ignore_index=True)
    combined.to_csv(TRAIN, index=False)
    print(f"train.csv: {len(train)} rows -> {len(combined)} rows")


if __name__ == "__main__":
    commands = {"split": split, "append": append}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]]()

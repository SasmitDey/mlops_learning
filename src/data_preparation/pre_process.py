from pathlib import Path

import pandas as pd
import yaml


def preprocess_data(
    input_path: str = "data/train.csv",
    datetime_col: str = "datetime",
    train_ratio: float = 0.8,
) -> None:
    """Reads raw CSV data, cleans it, splits sequentially by time, and saves to the same folder."""
    input_file = Path(input_path)
    out_dir = input_file.parent

    # Load dataset
    df = pd.read_csv(input_file)

    # Sort by datetime before dropping to ensure the time-based split is accurate
    if datetime_col in df.columns:
        df[datetime_col] = pd.to_datetime(df[datetime_col])
        df = df.sort_values(by=datetime_col).reset_index(drop=True)
        df = df.drop(columns=[datetime_col])

    # Drop duplicate rows
    df = df.drop_duplicates().reset_index(drop=True)

    # Split sequentially (first 80% train, last 20% test)
    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    # Save to separate CSV files in the same 'data' directory
    train_file = out_dir / "train_split.csv"
    test_file = out_dir / "test_split.csv"

    train_df.to_csv(train_file, index=False)
    test_df.to_csv(test_file, index=False)

    print(f"Saved {len(train_df)} training rows to {train_file}")
    print(f"Saved {len(test_df)} testing rows to {test_file}")


if __name__ == "__main__":
    with open("params.yaml") as f:
        params = yaml.safe_load(f)

    preprocess_data(train_ratio=params["preprocess"]["train_ratio"])

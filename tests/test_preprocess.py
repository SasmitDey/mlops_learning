import numpy as np
import pandas as pd

from src.data_preparation.pre_process import preprocess_data


def make_raw_csv(tmp_path, n=100, extra_rows=None):
    """A small raw file. 'rentals' counts 0..n-1 in time order, so we can check the order later."""
    df = pd.DataFrame(
        {
            "datetime": pd.date_range("2018-01-01", periods=n, freq="h"),
            "temperature": np.linspace(-5, 25, n),
            "humidity": np.linspace(30, 90, n),
            "rentals": np.arange(n),
        }
    )
    if extra_rows is not None:
        df = pd.concat([df, extra_rows], ignore_index=True)
    # Shuffle, so the script has to sort by time itself.
    df = df.sample(frac=1, random_state=0)
    path = tmp_path / "raw.csv"
    df.to_csv(path, index=False)
    return path


def run_and_load(tmp_path, path, **kwargs):
    preprocess_data(input_path=str(path), **kwargs)
    train = pd.read_csv(tmp_path / "train_split.csv")
    test = pd.read_csv(tmp_path / "test_split.csv")
    return train, test


def test_duplicate_rows_are_removed(tmp_path):
    base = pd.read_csv(make_raw_csv(tmp_path, n=50))
    duplicate = base.iloc[[3]]  # an exact copy of one row
    path = make_raw_csv(tmp_path, n=50, extra_rows=duplicate)

    train, test = run_and_load(tmp_path, path)

    assert len(train) + len(test) == 50


def test_output_has_no_missing_values_and_no_datetime(tmp_path):
    path = make_raw_csv(tmp_path)

    train, test = run_and_load(tmp_path, path)

    assert not train.isna().any().any()
    assert not test.isna().any().any()
    assert "datetime" not in train.columns
    assert "datetime" not in test.columns


def test_split_is_80_20_and_in_time_order(tmp_path):
    path = make_raw_csv(tmp_path, n=100)

    train, test = run_and_load(tmp_path, path, train_ratio=0.8)

    assert len(train) == 80
    assert len(test) == 20
    # 'rentals' is the time order marker: every training row comes before every test row.
    assert train["rentals"].max() < test["rentals"].min()

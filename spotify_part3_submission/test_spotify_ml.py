"""Tests for the machine-learning helper functions."""

import pandas as pd

from spotify_eda import NUMERIC_FEATURES
from spotify_ml import (
    CATEGORICAL_FEATURES,
    make_preprocessor,
    metric_row,
    split_model_data,
    tuning_subset,
)


def example_model_data() -> pd.DataFrame:
    """Returns a small balanced-enough table for split/preprocess tests."""
    rows = []
    for index in range(40):
        row = {
            "high_popularity": index % 5 == 0,
            "explicit": index % 2 == 0,
            "mode": index % 2,
            "time_signature": 4,
            "key": index % 12,
            "track_genre": "pop" if index % 2 == 0 else "rock",
        }
        for number, feature in enumerate(NUMERIC_FEATURES):
            row[feature] = (index + number) / 100
        rows.append(row)
    return pd.DataFrame(rows)


def test_split_model_data() -> None:
    """Checks that the three model splits cover every row."""
    data = example_model_data()
    split = split_model_data(data)
    x_train, x_val, x_test, y_train, y_val, y_test = split
    assert len(x_train) + len(x_val) + len(x_test) == len(data)
    assert len(y_train) == len(x_train)
    assert len(y_val) == len(x_val)
    assert len(y_test) == len(x_test)
    assert y_train.any()
    assert y_val.any()
    assert y_test.any()


def test_preprocessor() -> None:
    """Checks that all chosen model columns are transformed."""
    data = example_model_data()
    x = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    transformed = make_preprocessor().fit_transform(x)
    assert transformed.shape[0] == len(data)
    assert transformed.shape[1] == len(NUMERIC_FEATURES + CATEGORICAL_FEATURES)


def test_tuning_subset_and_metrics() -> None:
    """Checks tuning-size limiting and metric calculations."""
    data = example_model_data()
    x = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = data["high_popularity"]
    x_small, y_small = tuning_subset(x, y, max_rows=20)
    assert len(x_small) == 20
    assert len(y_small) == 20
    assert y_small.any()

    row = metric_row(
        "test",
        pd.Series([True, True, False, False]),
        [True, False, True, False],
        0.5,
    )
    assert row["accuracy"] == 0.5
    assert row["precision"] == 0.5
    assert row["recall"] == 0.5
    assert row["f1"] == 0.5


def main() -> None:
    """Runs the tests in this file."""
    test_split_model_data()
    test_preprocessor()
    test_tuning_subset_and_metrics()
    print("All ML tests passed!")


if __name__ == "__main__":
    main()

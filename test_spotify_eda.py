"""Tests for spotify_eda.py."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from spotify_eda import (
    clean_genre_entries,
    clean_unique_tracks,
    instrumentalness_bins,
    seven_number_summary,
    spearman_correlations,
    write_outputs,
)


def example_data() -> pd.DataFrame:
    """Returns a small dataset with a duplicate and missing row."""
    return pd.DataFrame(
        {
            "Unnamed: 0": [0, 1, 2, 3],
            "track_id": ["a", "a", "b", "c"],
            "artists": ["Artist A", "Artist A", "Artist B", None],
            "album_name": ["Album A", "Album A", "Album B", None],
            "track_name": ["Song A", "Song A", "Song B", None],
            "popularity": [10, 10, 80, 50],
            "duration_ms": [120000, 120000, 180000, 240000],
            "explicit": [False, False, True, False],
            "danceability": [0.1, 0.1, 0.8, 0.5],
            "energy": [0.2, 0.2, 0.9, 0.5],
            "loudness": [-12.0, -12.0, -4.0, -8.0],
            "speechiness": [0.02, 0.02, 0.2, 0.05],
            "acousticness": [0.9, 0.9, 0.1, 0.5],
            "instrumentalness": [0.8, 0.8, 0.0, 0.1],
            "liveness": [0.1, 0.1, 0.3, 0.2],
            "valence": [0.2, 0.2, 0.7, 0.5],
            "tempo": [80.0, 80.0, 140.0, 110.0],
            "track_genre": ["ambient", "study", "pop", "rock"],
        }
    )


def test_cleaning() -> None:
    """Tests missing-value, index-column, and duplicate handling."""
    genre_data = clean_genre_entries(example_data())
    assert len(genre_data) == 3
    assert "Unnamed: 0" not in genre_data.columns
    assert genre_data.isna().sum().sum() == 0
    duration = genre_data.loc[
        genre_data["track_id"] == "b", "duration_min"
    ].iloc[0]
    is_popular = genre_data.loc[
        genre_data["track_id"] == "b", "high_popularity"
    ].iloc[0]
    assert duration == 3
    assert is_popular

    unique = clean_unique_tracks(genre_data)
    assert len(unique) == 2
    assert unique["track_id"].nunique() == 2


def test_summary_and_correlations() -> None:
    """Tests summary structure and correlation calculations."""
    unique = clean_unique_tracks(clean_genre_entries(example_data()))
    summary = seven_number_summary(unique)
    assert "popularity" in summary.index
    assert list(summary.columns) == [
        "mean", "std", "min", "q1", "median", "q3", "max"
    ]
    assert summary.loc["popularity", "min"] == 10
    assert summary.loc["popularity", "max"] == 80

    correlations = spearman_correlations(unique)
    assert set(correlations["feature"]) == {
        "danceability",
        "energy",
        "loudness",
        "speechiness",
        "acousticness",
        "instrumentalness",
        "liveness",
        "valence",
        "tempo",
        "duration_min",
    }
    danceability = correlations[
        correlations["feature"] == "danceability"
    ]["rho"].iloc[0]
    assert abs(danceability - 1) < 0.000001


def test_bins_and_output_files() -> None:
    """Tests bin counts and confirms that output files are created."""
    genre_data = clean_genre_entries(example_data())
    unique = clean_unique_tracks(genre_data)
    binned = instrumentalness_bins(unique)
    assert binned["count"].sum() == len(unique)

    with TemporaryDirectory() as directory:
        write_outputs(genre_data, unique, directory)
        expected = [
            "seven_number_summary.csv",
            "spearman_correlations.csv",
            "genre_summary_entries.csv",
            "genre_summary_unique_tracks.csv",
            "genre_counts.csv",
            "instrumentalness_summary.csv",
            "popularity_distribution.png",
            "feature_correlations.png",
            "top_genres.png",
            "instrumentalness_popularity.png",
        ]
        for name in expected:
            file_path = Path(directory) / name
            assert file_path.exists()
            assert file_path.stat().st_size > 0


def main() -> None:
    """Runs all tests."""
    test_cleaning()
    test_summary_and_correlations()
    test_bins_and_output_files()
    print("All tests passed!")


if __name__ == "__main__":
    main()

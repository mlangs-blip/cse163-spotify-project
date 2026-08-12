"""Runs the full Spotify popularity project."""

from spotify_eda import (
    clean_genre_entries,
    clean_unique_tracks,
    kruskal_genre_test,
    load_data,
    write_outputs,
)
from spotify_ml import run_ml_analysis


def main() -> None:
    """Loads the data and reproduces all tables, tests, and plots."""
    raw = load_data("dataset.csv")
    genre_data = clean_genre_entries(raw)
    unique_tracks = clean_unique_tracks(genre_data)

    write_outputs(genre_data, unique_tracks, "output")
    statistic, p_value = kruskal_genre_test(unique_tracks)
    ml_results = run_ml_analysis(unique_tracks, "output")

    print(f"Raw rows: {len(raw)}")
    print(f"Complete genre-entry rows: {len(genre_data)}")
    print(f"Unique tracks: {len(unique_tracks)}")
    print(f"Highly popular tracks: {unique_tracks['high_popularity'].sum()}")
    print(f"Kruskal-Wallis H: {statistic:.2f}")
    print(f"Kruskal-Wallis p-value: {p_value:.3g}")
    print(f"Final model: {ml_results['final_model']}")
    print(f"Final threshold: {ml_results['final_threshold']:.2f}")
    print(ml_results["metrics"].to_string(index=False))


if __name__ == "__main__":
    main()

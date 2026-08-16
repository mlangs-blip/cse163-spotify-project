"""Exploratory data analysis for the Spotify tracks dataset."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import kruskal, spearmanr

SELECTED_GENRES = [
    "pop",
    "hip-hop",
    "rock",
    "electronic",
    "edm",
    "jazz",
    "classical",
    "metal",
    "k-pop",
    "indie",
    "r-n-b",
    "country",
]

NUMERIC_FEATURES = [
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
]


def load_data(file_name: str | Path) -> pd.DataFrame:
    """Loads and returns the Spotify CSV data."""
    return pd.read_csv(file_name)


def clean_genre_entries(data: pd.DataFrame) -> pd.DataFrame:
    """Cleans rows while preserving repeated track-genre assignments."""
    cleaned = data.copy()
    if "Unnamed: 0" in cleaned.columns:
        cleaned = cleaned.drop(columns="Unnamed: 0")

    required = ["track_id", "artists", "album_name", "track_name"]
    cleaned = cleaned.dropna(subset=required).copy()
    cleaned["duration_min"] = cleaned["duration_ms"] / 60000
    cleaned["high_popularity"] = cleaned["popularity"] >= 70
    return cleaned


def clean_unique_tracks(data: pd.DataFrame) -> pd.DataFrame:
    """Keeps one row per track ID for track-level analysis."""
    return data.drop_duplicates(subset="track_id").copy()


def seven_number_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Returns seven-number summaries for the variables of interest."""
    columns = ["popularity"] + NUMERIC_FEATURES
    summary = data[columns].describe().T
    summary = summary[["mean", "std", "min", "25%", "50%", "75%", "max"]]
    return summary.rename(
        columns={"25%": "q1", "50%": "median", "75%": "q3"}
    )


def spearman_correlations(data: pd.DataFrame) -> pd.DataFrame:
    """Computes Spearman correlations with popularity."""
    rows = []
    for feature in NUMERIC_FEATURES:
        rho, p_value = spearmanr(data[feature], data["popularity"])
        rows.append({"feature": feature, "rho": rho, "p_value": p_value})
    result = pd.DataFrame(rows)
    result["absolute_rho"] = result["rho"].abs()
    return result.sort_values("absolute_rho", ascending=False)


def genre_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Summarizes track count and popularity by genre."""
    summary = data.groupby("track_genre").agg(
        count=("popularity", "size"),
        mean_popularity=("popularity", "mean"),
        median_popularity=("popularity", "median"),
    )
    return summary.sort_values(
        ["median_popularity", "mean_popularity"], ascending=False
    )


def kruskal_genre_test(data: pd.DataFrame) -> tuple[float, float]:
    """Runs a Kruskal-Wallis test across the genre groups."""
    groups = [
        group["popularity"].to_numpy()
        for _, group in data.groupby("track_genre")
    ]
    statistic, p_value = kruskal(*groups)
    return float(statistic), float(p_value)


def save_popularity_histogram(
    data: pd.DataFrame, output_file: str | Path
) -> None:
    """Saves a histogram of Spotify popularity scores."""
    plt.figure(figsize=(8, 4.6))
    plt.hist(data["popularity"], bins=20, edgecolor="black")
    plt.title("Distribution of Spotify Track Popularity")
    plt.xlabel("Popularity score")
    plt.ylabel("Number of unique tracks")
    plt.tight_layout()
    plt.savefig(output_file, dpi=200)
    plt.close()


def save_correlation_plot(
    correlations: pd.DataFrame, output_file: str | Path
) -> None:
    """Saves a horizontal bar plot of Spearman correlations."""
    ordered = correlations.sort_values("rho")
    plt.figure(figsize=(8, 5.2))
    plt.barh(ordered["feature"], ordered["rho"])
    plt.axvline(0, linewidth=1)
    plt.title("Audio-Feature Correlations with Popularity")
    plt.xlabel("Spearman correlation (rho)")
    plt.ylabel("Audio feature")
    plt.tight_layout()
    plt.savefig(output_file, dpi=200)
    plt.close()


def save_top_genres_plot(
    summary: pd.DataFrame, output_file: str | Path
) -> None:
    """Saves median popularity for the top genres with 100+ tracks."""
    eligible = summary[summary["count"] >= 100]
    top = eligible.head(15).sort_values("median_popularity")
    plt.figure(figsize=(8, 5.5))
    plt.barh(top.index, top["median_popularity"])
    plt.title("Genres with the Highest Median Popularity")
    plt.xlabel("Median popularity score")
    plt.ylabel("Genre")
    plt.tight_layout()
    plt.savefig(output_file, dpi=200)
    plt.close()


def genre_feature_correlations(data: pd.DataFrame) -> pd.DataFrame:
    """Computes feature-popularity correlations inside selected genres."""
    rows = []
    for genre in SELECTED_GENRES:
        genre_data = data[data["track_genre"] == genre].drop_duplicates(
            subset="track_id"
        )
        row = {"track_genre": genre}
        for feature in NUMERIC_FEATURES:
            rho, _ = spearmanr(genre_data[feature], genre_data["popularity"])
            row[feature] = rho
        rows.append(row)
    return pd.DataFrame(rows).set_index("track_genre")


def save_genre_correlation_heatmap(
    correlations: pd.DataFrame, output_file: str | Path
) -> None:
    """Saves a heat map of within-genre feature correlations."""
    plt.figure(figsize=(10, 6.5))
    image = plt.imshow(
        correlations.to_numpy(), aspect="auto", vmin=-0.4, vmax=0.4
    )
    plt.colorbar(image, label="Spearman correlation (rho)")
    plt.xticks(
        range(len(correlations.columns)),
        correlations.columns,
        rotation=55,
        ha="right",
    )
    plt.yticks(range(len(correlations.index)), correlations.index)
    plt.title("Audio-Feature Correlations with Popularity by Genre")
    plt.xlabel("Audio feature")
    plt.ylabel("Genre")
    plt.tight_layout()
    plt.savefig(output_file, dpi=200)
    plt.close()


def instrumentalness_bins(data: pd.DataFrame) -> pd.DataFrame:
    """Groups tracks into interpretable instrumentalness ranges."""
    bins = [-0.000001, 0, 0.01, 0.1, 0.5, 1.0]
    labels = ["0", "0-0.01", "0.01-0.1", "0.1-0.5", "0.5-1.0"]
    groups = pd.cut(
        data["instrumentalness"],
        bins=bins,
        labels=labels,
        include_lowest=True,
    )
    result = data.assign(instrumentalness_group=groups)
    return result.groupby(
        "instrumentalness_group", observed=False
    ).agg(
        mean_popularity=("popularity", "mean"),
        count=("popularity", "size"),
    )


def save_instrumentalness_plot(
    binned: pd.DataFrame, output_file: str | Path
) -> None:
    """Saves mean popularity by instrumentalness range."""
    plt.figure(figsize=(8, 4.8))
    plt.bar(binned.index.astype(str), binned["mean_popularity"])
    plt.title("Mean Popularity by Instrumentalness Range")
    plt.xlabel("Instrumentalness")
    plt.ylabel("Mean popularity score")
    plt.tight_layout()
    plt.savefig(output_file, dpi=200)
    plt.close()


def write_outputs(
    genre_data: pd.DataFrame,
    unique_tracks: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """Writes analysis tables and plots into the output directory."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    summary = seven_number_summary(unique_tracks)
    correlations = spearman_correlations(unique_tracks)
    genre_entries = genre_summary(genre_data)
    unique_genres = genre_summary(unique_tracks)
    genre_counts = genre_data["track_genre"].value_counts().sort_index()
    binned = instrumentalness_bins(unique_tracks)
    genre_correlations = genre_feature_correlations(genre_data)

    summary.to_csv(output / "seven_number_summary.csv")
    correlations.to_csv(output / "spearman_correlations.csv", index=False)
    genre_entries.to_csv(output / "genre_summary_entries.csv")
    unique_genres.to_csv(output / "genre_summary_unique_tracks.csv")
    genre_counts.rename("count").to_csv(output / "genre_counts.csv")
    binned.to_csv(output / "instrumentalness_summary.csv")
    genre_correlations.to_csv(output / "genre_feature_correlations.csv")

    save_popularity_histogram(
        unique_tracks, output / "popularity_distribution.png"
    )
    save_correlation_plot(
        correlations, output / "feature_correlations.png"
    )
    save_top_genres_plot(genre_entries, output / "top_genres.png")
    save_instrumentalness_plot(
        binned, output / "instrumentalness_popularity.png"
    )
    save_genre_correlation_heatmap(
        genre_correlations, output / "genre_feature_correlations.png"
    )


def main() -> None:
    """Runs the complete exploratory data analysis."""
    raw = load_data("dataset.csv")
    genre_data = clean_genre_entries(raw)
    unique_tracks = clean_unique_tracks(genre_data)
    write_outputs(genre_data, unique_tracks, "output")

    statistic, p_value = kruskal_genre_test(unique_tracks)
    print(f"Raw data shape: {raw.shape}")
    print(f"Genre-entry shape after missing-data cleaning: {genre_data.shape}")
    print(f"Unique-track shape: {unique_tracks.shape}")
    print(f"Missing values in unique-track data: "
          f"{unique_tracks.isna().sum().sum()}")
    print(f"Unique genres in raw cleaned data: "
          f"{genre_data['track_genre'].nunique()}")
    print(f"Highly popular tracks: "
          f"{unique_tracks['high_popularity'].sum()}")
    print(f"Kruskal-Wallis statistic: {statistic:.3f}")
    print(f"Kruskal-Wallis p-value: {p_value:.6g}")


if __name__ == "__main__":
    main()

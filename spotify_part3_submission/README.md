# Spotify Popularity Project - CSE 163

This project looks at which Spotify audio features are connected to track popularity, whether those patterns change by genre, and whether audio features plus basic metadata can predict if a track has a popularity score of 70 or higher.

## Files

- `spotify_project.py` - main script that runs the complete project.
- `spotify_eda.py` - data cleaning, summary tables, statistical tests, genre analysis, and EDA visualizations.
- `spotify_ml.py` - train/validation/test splitting, model tuning, evaluation, and machine-learning visualizations.
- `test_spotify_eda.py` - assert-based tests for cleaning, summaries, correlations, binning, and output files.
- `test_spotify_ml.py` - assert-based tests for model data splitting, preprocessing, tuning subsets, and metrics.
- `requirements.txt` - Python libraries used by the project.
- `output/` - generated CSV tables and PNG visualizations used in the report.

## Dataset

The project uses the Spotify Tracks Dataset by Maharshi Pandya on Hugging Face.

Dataset page:
https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset

Direct CSV:
https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv?download=true

Download the file and save it in the project folder as exactly:

`dataset.csv`

The dataset is not required to be committed to the repository because it can be downloaded from the link above.

## Setup

I used Python 3.13, but the project should work with a recent Python 3 version that supports the libraries below.

From the project folder, install the dependencies with:

```bash
pip install -r requirements.txt
```

## Run the project

1. Download `dataset.csv` using the link above.
2. Put `dataset.csv` in the same folder as the Python files.
3. Open a terminal in that folder.
4. Run:

```bash
python spotify_project.py
```

The script creates an `output` folder if one does not already exist. It writes the summary tables and figures used in the report there. Model tuning can take a little longer than the EDA because several random-forest and gradient-boosting settings are tested.

## Run the tests

Run both testing files:

```bash
python test_spotify_eda.py
python test_spotify_ml.py
```

Both should end with a message saying that all tests passed.

## Check code style

The course requires `flake8`. If it is not already installed, install it with:

```bash
pip install flake8
```

Then run:

```bash
flake8 spotify_project.py spotify_eda.py spotify_ml.py test_spotify_eda.py test_spotify_ml.py
```

## Main outputs

The most important generated files are:

- `seven_number_summary.csv`
- `spearman_correlations.csv`
- `genre_summary_entries.csv`
- `genre_feature_correlations.csv`
- `model_metrics.csv`
- `model_tuning.csv`
- `feature_importance.csv`
- `popularity_distribution.png`
- `feature_correlations.png`
- `top_genres.png`
- `instrumentalness_popularity.png`
- `genre_feature_correlations.png`
- `model_comparison.png`
- `final_confusion_matrix.png`
- `feature_importance.png`

## Reproducing the report

Running `spotify_project.py` with the downloaded dataset reproduces the numeric results and figures used in the final report. The random state is fixed at 42 so the train/validation/test split and model results are reproducible.

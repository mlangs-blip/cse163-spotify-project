"""Machine-learning analysis for the Spotify popularity project."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from spotify_eda import NUMERIC_FEATURES

RANDOM_STATE = 42
CATEGORICAL_FEATURES = [
    "explicit",
    "mode",
    "time_signature",
    "key",
    "track_genre",
]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def split_model_data(data: pd.DataFrame):
    """Creates stratified train, validation, and test sets."""
    x = data[MODEL_FEATURES]
    y = data["high_popularity"]
    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=0.125,
        random_state=RANDOM_STATE,
        stratify=y_train_val,
    )
    return x_train, x_val, x_test, y_train, y_val, y_test


def make_preprocessor() -> ColumnTransformer:
    """Makes preprocessing for numeric and categorical model features."""
    return ColumnTransformer(
        [
            ("numeric", "passthrough", NUMERIC_FEATURES),
            (
                "categorical",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value", unknown_value=-1
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
    )


def tuning_subset(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    max_rows: int = 30000,
):
    """Returns a stratified subset so model tuning does not take forever."""
    if len(x_train) <= max_rows:
        return x_train, y_train
    x_small, _, y_small, _ = train_test_split(
        x_train,
        y_train,
        train_size=max_rows,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )
    return x_small, y_small


def validation_f1(
    model: Pipeline, x_val: pd.DataFrame, y_val: pd.Series
) -> float:
    """Returns F1 on the validation set using the default threshold."""
    predictions = model.predict(x_val)
    return float(f1_score(y_val, predictions, zero_division=0))


def tune_random_forest(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[Pipeline, dict, float]:
    """Tries a few random-forest settings and keeps the best one."""
    settings = [
        {
            "n_estimators": 100,
            "max_depth": 12,
            "min_samples_leaf": 2,
            "max_features": "sqrt",
        },
        {
            "n_estimators": 150,
            "max_depth": 18,
            "min_samples_leaf": 2,
            "max_features": "sqrt",
        },
        {
            "n_estimators": 150,
            "max_depth": None,
            "min_samples_leaf": 4,
            "max_features": 0.5,
        },
    ]
    x_small, y_small = tuning_subset(x_train, y_train, max_rows=30000)
    best_score = -1.0
    best_params = settings[0]
    for params in settings:
        model = RandomForestClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **params,
        )
        pipe = Pipeline(
            [("preprocess", make_preprocessor()), ("model", model)]
        )
        pipe.fit(x_small, y_small)
        score = validation_f1(pipe, x_val, y_val)
        if score > best_score:
            best_score = score
            best_params = params
    final_model = RandomForestClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        **best_params,
    )
    best = Pipeline(
        [("preprocess", make_preprocessor()), ("model", final_model)]
    )
    best.fit(x_train, y_train)
    return best, best_params, best_score


def tune_gradient_boosting(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[Pipeline, dict, float]:
    """Tries a few boosting settings and keeps the best one."""
    settings = [
        {
            "learning_rate": 0.05,
            "max_iter": 100,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 30,
            "l2_regularization": 0.5,
        },
        {
            "learning_rate": 0.08,
            "max_iter": 140,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 30,
            "l2_regularization": 0.5,
        },
        {
            "learning_rate": 0.12,
            "max_iter": 120,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 20,
            "l2_regularization": 1.0,
        },
    ]
    x_small, y_small = tuning_subset(x_train, y_train, max_rows=30000)
    best_score = -1.0
    best_params = settings[0]
    for params in settings:
        model = HistGradientBoostingClassifier(
            class_weight="balanced",
            categorical_features=list(
                range(len(NUMERIC_FEATURES), len(MODEL_FEATURES))
            ),
            random_state=RANDOM_STATE,
            **params,
        )
        pipe = Pipeline(
            [("preprocess", make_preprocessor()), ("model", model)]
        )
        pipe.fit(x_small, y_small)
        score = validation_f1(pipe, x_val, y_val)
        if score > best_score:
            best_score = score
            best_params = params
    final_model = HistGradientBoostingClassifier(
        class_weight="balanced",
        categorical_features=list(
            range(len(NUMERIC_FEATURES), len(MODEL_FEATURES))
        ),
        random_state=RANDOM_STATE,
        **best_params,
    )
    best = Pipeline(
        [("preprocess", make_preprocessor()), ("model", final_model)]
    )
    best.fit(x_train, y_train)
    return best, best_params, best_score


def choose_threshold(
    model: Pipeline, x_val: pd.DataFrame, y_val: pd.Series
) -> tuple[float, float]:
    """Chooses a probability threshold using validation-set F1 score."""
    probabilities = model.predict_proba(x_val)[:, 1]
    best_threshold = 0.5
    best_f1 = -1.0
    for step in range(40, 91, 5):
        threshold = step / 100
        predictions = probabilities >= threshold
        score = f1_score(y_val, predictions, zero_division=0)
        if score > best_f1:
            best_threshold = threshold
            best_f1 = score
    return best_threshold, float(best_f1)


def metric_row(
    name: str,
    y_true: pd.Series,
    predictions,
    threshold: float,
    tuning_f1: float | None = None,
) -> dict:
    """Returns one row of model evaluation metrics."""
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "threshold": threshold,
        "tuning_f1": tuning_f1,
    }


def evaluate_model(
    name: str,
    model: Pipeline,
    threshold: float,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    tuning_f1: float,
) -> tuple[dict, list[list[int]]]:
    """Evaluates one trained model on the untouched test set."""
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = probabilities >= threshold
    row = metric_row(name, y_test, predictions, threshold, tuning_f1)
    matrix = confusion_matrix(y_test, predictions).tolist()
    return row, matrix


def save_model_comparison(
    metrics: pd.DataFrame, output_file: str | Path
) -> None:
    """Saves precision, recall, and F1 for the three model choices."""
    plot_data = metrics.set_index("model")[["precision", "recall", "f1"]]
    plot_data.plot(kind="bar", figsize=(8, 5))
    plt.title("Model Performance on Highly Popular Tracks")
    plt.ylabel("Score")
    plt.xlabel("Model")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_file, dpi=200)
    plt.close()


def save_confusion_matrix(
    matrix: list[list[int]], model_name: str, output_file: str | Path
) -> None:
    """Saves the confusion matrix for the selected final model."""
    plt.figure(figsize=(5.5, 4.8))
    plt.imshow(matrix)
    plt.title(f"Confusion Matrix: {model_name}")
    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.xticks([0, 1], ["Not 70+", "70+"])
    plt.yticks([0, 1], ["Not 70+", "70+"])
    for row in range(2):
        for col in range(2):
            plt.text(col, row, str(matrix[row][col]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(output_file, dpi=200)
    plt.close()


def save_permutation_importance(
    model: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    output_file: str | Path,
    csv_file: str | Path,
) -> pd.DataFrame:
    """Calculates simple test-set permutation importance for raw features."""
    if len(x_test) > 5000:
        sample = x_test.sample(5000, random_state=RANDOM_STATE)
        sample_y = y_test.loc[sample.index]
    else:
        sample = x_test
        sample_y = y_test
    result = permutation_importance(
        model,
        sample,
        sample_y,
        scoring="f1",
        n_repeats=3,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    importance = pd.DataFrame(
        {
            "feature": MODEL_FEATURES,
            "importance": result.importances_mean,
        }
    ).sort_values("importance", ascending=False)
    importance.to_csv(csv_file, index=False)
    ordered = importance.sort_values("importance")
    plt.figure(figsize=(8, 5.5))
    plt.barh(ordered["feature"], ordered["importance"])
    plt.title("Permutation Importance for Final Model")
    plt.xlabel("Decrease in F1 when feature is shuffled")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(output_file, dpi=200)
    plt.close()
    return importance


def run_ml_analysis(
    data: pd.DataFrame, output_dir: str | Path = "output"
) -> dict:
    """Runs the baseline, model tuning, testing, and ML plots."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    split = split_model_data(data)
    x_train, x_val, x_test, y_train, y_val, y_test = split

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(x_train, y_train)
    baseline_predictions = baseline.predict(x_test)
    rows = [
        metric_row(
            "Majority baseline",
            y_test,
            baseline_predictions,
            0.5,
        )
    ]

    forest, forest_params, forest_tuning_f1 = tune_random_forest(
        x_train, y_train, x_val, y_val
    )
    forest_threshold, forest_val_f1 = choose_threshold(
        forest, x_val, y_val
    )
    forest_row, forest_matrix = evaluate_model(
        "Random forest",
        forest,
        forest_threshold,
        x_test,
        y_test,
        forest_tuning_f1,
    )
    rows.append(forest_row)

    boosting, boosting_params, boosting_tuning_f1 = tune_gradient_boosting(
        x_train, y_train, x_val, y_val
    )
    boosting_threshold, boosting_val_f1 = choose_threshold(
        boosting, x_val, y_val
    )
    boosting_row, boosting_matrix = evaluate_model(
        "Gradient boosting",
        boosting,
        boosting_threshold,
        x_test,
        y_test,
        boosting_tuning_f1,
    )
    rows.append(boosting_row)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / "model_metrics.csv", index=False)
    save_model_comparison(metrics, output / "model_comparison.png")

    if forest_val_f1 >= boosting_val_f1:
        final_name = "Random forest"
        final_model = forest
        final_matrix = forest_matrix
        final_threshold = forest_threshold
    else:
        final_name = "Gradient boosting"
        final_model = boosting
        final_matrix = boosting_matrix
        final_threshold = boosting_threshold

    save_confusion_matrix(
        final_matrix,
        final_name,
        output / "final_confusion_matrix.png",
    )
    importance = save_permutation_importance(
        final_model,
        x_test,
        y_test,
        output / "feature_importance.png",
        output / "feature_importance.csv",
    )

    parameter_rows = [
        {
            "model": "Random forest",
            "tuning_f1": forest_tuning_f1,
            "validation_f1": forest_val_f1,
            "threshold": forest_threshold,
            "parameters": str(forest_params),
        },
        {
            "model": "Gradient boosting",
            "tuning_f1": boosting_tuning_f1,
            "validation_f1": boosting_val_f1,
            "threshold": boosting_threshold,
            "parameters": str(boosting_params),
        },
    ]
    pd.DataFrame(parameter_rows).to_csv(
        output / "model_tuning.csv", index=False
    )
    return {
        "metrics": metrics,
        "forest_params": forest_params,
        "boosting_params": boosting_params,
        "forest_val_f1": forest_val_f1,
        "boosting_val_f1": boosting_val_f1,
        "final_model": final_name,
        "final_threshold": final_threshold,
        "final_matrix": final_matrix,
        "importance": importance,
    }

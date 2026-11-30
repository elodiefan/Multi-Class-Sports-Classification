"""Repeated student-grouped evaluation for locked project models."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from preprocessing import (
    EASE_COL,
    LIKERT_COLS,
    MULTI_COLS,
    TEXT_COLS,
    combine_features,
    fit_tfidf_vectorizers,
    normalize_missing,
    numeric_cols,
)
from softmax_model import SoftmaxRegression


@dataclass
class PreparedFold:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def make_grouped_folds(ids, n_splits=5, seed=42):
    unique_ids = np.asarray(sorted(set(ids)))
    shuffled_ids = np.random.default_rng(seed).permutation(unique_ids)
    test_folds = np.array_split(shuffled_ids, n_splits)
    folds = []
    for test_ids in test_folds:
        train_ids = shuffled_ids[~np.isin(shuffled_ids, test_ids)]
        folds.append((train_ids, test_ids))
    return folds


def prepare_fold(train_df, test_df):
    train_normalized = normalize_missing(train_df).reset_index(drop=True)
    test_normalized = normalize_missing(test_df).reset_index(drop=True)
    feature_cols = train_normalized.columns.drop(["id", "label"])
    train_clean = train_normalized.dropna(
        subset=feature_cols, how="all"
    ).copy()

    vectorizers = fit_tfidf_vectorizers(train_clean)
    train_features = combine_features(train_clean, vectorizers)
    test_features = combine_features(test_normalized, vectorizers)

    train_medians = train_features[numeric_cols].median()
    train_features[numeric_cols] = train_features[numeric_cols].fillna(
        train_medians
    )
    test_features[numeric_cols] = test_features[numeric_cols].fillna(
        train_medians
    )
    test_features = test_features.reindex(columns=train_features.columns)

    train_features = train_features.reset_index(drop=True)
    test_features = test_features.reset_index(drop=True)
    y_train = train_clean["label"].reset_index(drop=True)
    y_test = test_normalized["label"].reset_index(drop=True)
    return PreparedFold(train_features, test_features, y_train, y_test)


def scale_numeric_features(train_features, test_features):
    scaled_train = train_features.copy()
    scaled_test = test_features.copy()
    scaled_train = scaled_train.astype({column: float for column in numeric_cols})
    scaled_test = scaled_test.astype({column: float for column in numeric_cols})
    scaler = StandardScaler()
    scaled_train.loc[:, numeric_cols] = scaler.fit_transform(
        train_features[numeric_cols]
    )
    scaled_test.loc[:, numeric_cols] = scaler.transform(
        test_features[numeric_cols]
    )
    return scaled_train, scaled_test


def build_locked_models(base_dir):
    """Use fixed model settings selected before post-selection evaluation.

    The tuning outputs themselves are excluded from this public distribution.
    The base_dir parameter is retained for compatibility with existing tests.
    """
    return {
        "KNN": KNeighborsClassifier(n_neighbors=3, metric="euclidean", weights="uniform", algorithm="brute"),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=2, criterion="gini", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=500, max_depth=8, max_features="log2", min_samples_leaf=1, random_state=42, n_jobs=-1),
        "Softmax Regression": SoftmaxRegression(learning_rate=0.1, l2_strength=0.01, max_iter=3000, tolerance=1e-6, patience=20),
    }


def summarize_fold_scores(scores):
    return (
        scores.groupby("model", sort=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            accuracy_min=("accuracy", "min"),
            accuracy_max=("accuracy", "max"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            macro_f1_min=("macro_f1", "min"),
            macro_f1_max=("macro_f1", "max"),
            folds=("accuracy", "size"),
        )
        .reset_index()
    )


def build_model_error_overlap(predictions):
    keys = ["repeat", "row_index"]
    rf = predictions[predictions["model"] == "Random Forest"][
        keys + ["true_label", "predicted_label", "correct"]
    ].rename(
        columns={
            "predicted_label": "rf_prediction",
            "correct": "rf_correct",
        }
    )
    softmax = predictions[predictions["model"] == "Softmax Regression"][
        keys + ["true_label", "predicted_label", "correct"]
    ].rename(
        columns={
            "predicted_label": "softmax_prediction",
            "correct": "softmax_correct",
        }
    )
    paired = rf.merge(
        softmax,
        on=keys,
        how="inner",
        suffixes=("_rf", "_softmax"),
        validate="one_to_one",
    )
    if not paired["true_label_rf"].equals(paired["true_label_softmax"]):
        raise ValueError("Paired model predictions have different true labels")
    conditions = [
        paired["rf_correct"] & paired["softmax_correct"],
        paired["rf_correct"] & ~paired["softmax_correct"],
        ~paired["rf_correct"] & paired["softmax_correct"],
        (~paired["rf_correct"] & ~paired["softmax_correct"])
        & (paired["rf_prediction"] == paired["softmax_prediction"]),
    ]
    choices = [
        "both_correct",
        "rf_only_correct",
        "softmax_only_correct",
        "both_wrong_same_prediction",
    ]
    paired["outcome"] = np.select(
        conditions, choices, default="both_wrong_different_predictions"
    )
    order = choices + ["both_wrong_different_predictions"]
    counts = paired["outcome"].value_counts().reindex(order, fill_value=0)
    result = counts.rename("count").reset_index()
    result["proportion"] = result["count"] / len(paired)
    return result


def build_rf_soccer_error_analysis(predictions, raw_df, repeat=0):
    subset = predictions[
        (predictions["repeat"] == repeat)
        & (predictions["model"] == "Random Forest")
        & (predictions["true_label"] == "Soccer")
    ].copy()
    raw = normalize_missing(raw_df).copy()
    raw["row_index"] = raw.index
    feature_columns = [EASE_COL, *LIKERT_COLS, *MULTI_COLS, *TEXT_COLS]
    selected = raw[["row_index", "id", *feature_columns]].copy()
    examples = subset.merge(
        selected, on="row_index", how="left", validate="one_to_one"
    )
    if "student_id" not in examples:
        examples["student_id"] = examples["id"]
    examples["outcome"] = np.where(
        examples["predicted_label"] == "Soccer",
        "Correct",
        "Predicted " + examples["predicted_label"].astype(str),
    )
    examples["ease"] = pd.to_numeric(examples[EASE_COL], errors="coerce")
    examples["missing_inputs"] = examples[feature_columns].isna().sum(axis=1)

    song = examples[TEXT_COLS[2]].fillna("").astype(str).str.lower()
    colour = examples[TEXT_COLS[1]].fillna("").astype(str).str.lower()
    location = examples[MULTI_COLS[0]].fillna("").astype(str).str.lower()
    season = examples[MULTI_COLS[1]].fillna("").astype(str).str.lower()
    music = examples[MULTI_COLS[2]].fillna("").astype(str).str.lower()
    food = examples[TEXT_COLS[0]].fillna("").astype(str).str.lower()
    examples["song_missing"] = examples[TEXT_COLS[2]].isna().astype(int)
    examples["song_has_waka"] = song.str.contains("waka", regex=False).astype(int)
    examples["song_has_take_me_out"] = song.str.contains(
        "take me out", regex=False
    ).astype(int)
    examples["colour_green"] = colour.str.contains("green", regex=False).astype(int)
    examples["colour_blue"] = colour.str.contains("blue", regex=False).astype(int)
    examples["colour_white"] = colour.str.contains("white", regex=False).astype(int)
    examples["indoor_facility"] = location.str.contains(
        "indoor facility", regex=False
    ).astype(int)
    examples["winter"] = season.str.contains("winter", regex=False).astype(int)
    examples["country_music"] = music.str.contains("country", regex=False).astype(int)
    examples["food_has_hot_dog"] = food.str.contains(
        r"hot\s*dogs?", regex=True
    ).astype(int)

    rate_columns = [
        "song_missing",
        "song_has_waka",
        "song_has_take_me_out",
        "colour_green",
        "colour_blue",
        "colour_white",
        "indoor_facility",
        "winter",
        "country_music",
        "food_has_hot_dog",
    ]
    summary = examples.groupby("outcome", sort=False).agg(
        count=("row_index", "size"),
        ease_mean=("ease", "mean"),
        missing_inputs_mean=("missing_inputs", "mean"),
        **{
            f"{column}_rate": (column, "mean")
            for column in rate_columns
        },
    ).reset_index()
    example_columns = [
        "row_index",
        "student_id",
        "predicted_label",
        "outcome",
        "ease",
        "missing_inputs",
        *rate_columns,
        TEXT_COLS[0],
        TEXT_COLS[1],
        TEXT_COLS[2],
    ]
    return summary, examples[example_columns]


def run_repeated_grouped_cv(
    df,
    base_dir,
    output_dir,
    repeats=5,
    n_splits=5,
    seeds=None,
    model_names=None,
):
    labels = ["Baseball", "Basketball", "Soccer"]
    if seeds is None:
        seeds = [11, 22, 33, 44, 55]
    if len(seeds) != repeats:
        raise ValueError("seeds must contain exactly one seed per repeat")

    available_names = list(build_locked_models(base_dir))
    if model_names is None:
        model_names = available_names
    unknown_names = set(model_names) - set(available_names)
    if unknown_names:
        raise ValueError(f"Unknown model names: {sorted(unknown_names)}")

    score_rows = []
    prediction_rows = []
    for repeat, seed in enumerate(seeds):
        folds = make_grouped_folds(df["id"], n_splits=n_splits, seed=seed)
        for fold_index, (train_ids, test_ids) in enumerate(folds):
            train_df = df[df["id"].isin(train_ids)].copy()
            test_df = df[df["id"].isin(test_ids)].copy()
            test_row_indices = test_df.index.to_numpy()
            prepared = prepare_fold(train_df, test_df)
            scaled_train, scaled_test = scale_numeric_features(
                prepared.X_train, prepared.X_test
            )
            models = build_locked_models(base_dir)
            for model_name in model_names:
                model = models[model_name]
                if model_name in ("KNN", "Softmax Regression"):
                    X_train = scaled_train.to_numpy(dtype=float)
                    X_test = scaled_test.to_numpy(dtype=float)
                else:
                    X_train = prepared.X_train.to_numpy(dtype=float)
                    X_test = prepared.X_test.to_numpy(dtype=float)

                model.fit(X_train, prepared.y_train.to_numpy())
                predictions = model.predict(X_test)
                accuracy = accuracy_score(prepared.y_test, predictions)
                macro_f1 = f1_score(
                    prepared.y_test,
                    predictions,
                    labels=labels,
                    average="macro",
                    zero_division=0,
                )
                score_rows.append(
                    {
                        "repeat": repeat,
                        "seed": seed,
                        "fold": fold_index,
                        "model": model_name,
                        "train_rows": len(prepared.y_train),
                        "test_rows": len(prepared.y_test),
                        "accuracy": float(accuracy),
                        "macro_f1": float(macro_f1),
                    }
                )
                for row_index, student_id, true_label, predicted_label in zip(
                    test_row_indices,
                    test_df["id"].to_numpy(),
                    prepared.y_test.to_numpy(),
                    predictions,
                ):
                    prediction_rows.append(
                        {
                            "repeat": repeat,
                            "seed": seed,
                            "fold": fold_index,
                            "model": model_name,
                            "row_index": int(row_index),
                            "student_id": student_id,
                            "true_label": true_label,
                            "predicted_label": predicted_label,
                            "correct": bool(true_label == predicted_label),
                        }
                    )

    fold_scores = pd.DataFrame(score_rows)
    predictions = pd.DataFrame(prediction_rows)
    score_summary = summarize_fold_scores(fold_scores)

    confusion_rows = []
    per_class_rows = []
    for model_name in model_names:
        subset = predictions[predictions["model"] == model_name]
        matrix = confusion_matrix(
            subset["true_label"], subset["predicted_label"], labels=labels
        )
        for true_index, true_label in enumerate(labels):
            for predicted_index, predicted_label in enumerate(labels):
                confusion_rows.append(
                    {
                        "model": model_name,
                        "true_label": true_label,
                        "predicted_label": predicted_label,
                        "count": int(matrix[true_index, predicted_index]),
                    }
                )
        precision, recall, f1, support = precision_recall_fscore_support(
            subset["true_label"],
            subset["predicted_label"],
            labels=labels,
            zero_division=0,
        )
        for index, label in enumerate(labels):
            per_class_rows.append(
                {
                    "model": model_name,
                    "class": label,
                    "precision": float(precision[index]),
                    "recall": float(recall[index]),
                    "f1": float(f1[index]),
                    "support": int(support[index]),
                }
            )

    confusion = pd.DataFrame(confusion_rows)
    per_class = pd.DataFrame(per_class_rows)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_scores.to_csv(output_dir / "fold_scores.csv", index=False)
    score_summary.to_csv(output_dir / "score_summary.csv", index=False)
    predictions.to_csv(output_dir / "out_of_fold_predictions.csv", index=False)
    confusion.to_csv(
        output_dir / "aggregate_confusion_matrices.csv", index=False
    )
    per_class.to_csv(output_dir / "aggregate_per_class.csv", index=False)
    overlap = None
    if {"Random Forest", "Softmax Regression"}.issubset(model_names):
        overlap = build_model_error_overlap(predictions)
        overlap.to_csv(output_dir / "model_error_overlap.csv", index=False)
    rf_error_summary = None
    rf_error_examples = None
    if "Random Forest" in model_names:
        rf_error_summary, rf_error_examples = build_rf_soccer_error_analysis(
            predictions, df, repeat=0
        )
        rf_error_summary.to_csv(
            output_dir / "rf_soccer_error_summary.csv", index=False
        )
        rf_error_examples.to_csv(
            output_dir / "rf_soccer_error_examples.csv", index=False
        )
    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "repeats": repeats,
                "n_splits": n_splits,
                "seeds": list(seeds),
                "models": list(model_names),
                "students": int(df["id"].nunique()),
                "rows": int(len(df)),
            },
            f,
            indent=2,
        )
    return {
        "fold_scores": fold_scores,
        "score_summary": score_summary,
        "predictions": predictions,
        "confusion": confusion,
        "per_class": per_class,
        "overlap": overlap,
        "rf_error_summary": rf_error_summary,
        "rf_error_examples": rf_error_examples,
    }


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent
    data = pd.read_csv(project_dir / "csc311_project_training_202609.csv")
    results = run_repeated_grouped_cv(
        data,
        base_dir=project_dir,
        output_dir=project_dir / "repeated_cv_results",
    )
    print(results["score_summary"].to_string(index=False))
    print("Saved results to", project_dir / "repeated_cv_results")

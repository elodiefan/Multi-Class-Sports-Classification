import sys
from pathlib import Path

import numpy as np
import pandas as pd


CODE_DIR = Path(__file__).resolve().parent.parent / "src"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from preprocessing import EASE_COL, LIKERT_COLS, MULTI_COLS, TEXT_COLS, numeric_cols
from repeated_grouped_cv import (
    build_model_error_overlap,
    build_rf_soccer_error_analysis,
    build_locked_models,
    make_grouped_folds,
    prepare_fold,
    run_repeated_grouped_cv,
    scale_numeric_features,
    summarize_fold_scores,
)


def make_row(student_id, label, ease, song, fully_empty=False):
    row = {"id": student_id, "label": label}
    for column in [EASE_COL, *LIKERT_COLS, *MULTI_COLS, *TEXT_COLS]:
        row[column] = np.nan if fully_empty else "Neutral"
    if not fully_empty:
        row[EASE_COL] = ease
        for column in LIKERT_COLS:
            row[column] = "Neutral"
        row[MULTI_COLS[0]] = "Indoor facility"
        row[MULTI_COLS[1]] = "Winter"
        row[MULTI_COLS[2]] = "Pop"
        row[TEXT_COLS[0]] = "training food"
        row[TEXT_COLS[1]] = "blue"
        row[TEXT_COLS[2]] = song
        row[TEXT_COLS[3]] = "training feeling"
        row[TEXT_COLS[4]] = "$20"
    return row


def test_grouped_folds_partition_each_student_once_without_overlap():
    ids = pd.Series(np.repeat(np.arange(1, 291), 3))

    folds = make_grouped_folds(ids, n_splits=5, seed=17)

    assert len(folds) == 5
    observed_test_ids = []
    for train_ids, test_ids in folds:
        assert len(train_ids) == 232
        assert len(test_ids) == 58
        assert set(train_ids).isdisjoint(test_ids)
        observed_test_ids.extend(test_ids)

    assert sorted(observed_test_ids) == list(range(1, 291))
    assert len(set(observed_test_ids)) == 290


def test_grouped_folds_are_deterministic_for_a_seed():
    ids = pd.Series(np.repeat(np.arange(1, 291), 3))

    first = make_grouped_folds(ids, n_splits=5, seed=91)
    second = make_grouped_folds(ids, n_splits=5, seed=91)

    assert [test.tolist() for _, test in first] == [
        test.tolist() for _, test in second
    ]


def test_prepare_fold_fits_features_on_training_rows_only():
    train_df = pd.DataFrame(
        [
            make_row(1, "Baseball", 2, "training anthem"),
            make_row(2, "Basketball", 4, "training music"),
            make_row(3, "Soccer", np.nan, np.nan, fully_empty=True),
        ]
    )
    test_df = pd.DataFrame(
        [make_row(4, "Soccer", np.nan, "testonlytoken")]
    )

    prepared = prepare_fold(train_df, test_df)

    assert prepared.y_train.tolist() == ["Baseball", "Basketball"]
    assert prepared.y_test.tolist() == ["Soccer"]
    assert prepared.X_train.index.tolist() == [0, 1]
    assert prepared.X_test.index.tolist() == [0]
    assert prepared.X_test.loc[0, "ease"] == 3.0
    assert not any("testonlytoken" in column for column in prepared.X_train.columns)
    assert prepared.X_train.columns.equals(prepared.X_test.columns)
    assert np.isfinite(prepared.X_train.to_numpy(dtype=float)).all()
    assert np.isfinite(prepared.X_test.to_numpy(dtype=float)).all()


def test_scale_numeric_features_changes_only_the_numeric_block():
    train = pd.DataFrame(
        {
            **{column: [1.0, 3.0] for column in numeric_cols},
            "binary_feature": [0.0, 1.0],
        }
    )
    test = pd.DataFrame(
        {
            **{column: [2.0] for column in numeric_cols},
            "binary_feature": [1.0],
        }
    )

    scaled_train, scaled_test = scale_numeric_features(train, test)

    for column in numeric_cols:
        assert scaled_train[column].tolist() == [-1.0, 1.0]
        assert scaled_test[column].tolist() == [0.0]
    assert scaled_train["binary_feature"].tolist() == [0.0, 1.0]
    assert scaled_test["binary_feature"].tolist() == [1.0]
    assert train["ease"].tolist() == [1.0, 3.0]


def test_build_locked_models_reuses_selected_configurations():
    models = build_locked_models(CODE_DIR)

    assert list(models) == [
        "KNN",
        "Decision Tree",
        "Random Forest",
        "Softmax Regression",
    ]
    assert models["KNN"].get_params()["n_neighbors"] == 3
    assert models["KNN"].get_params()["metric"] == "euclidean"
    assert models["Decision Tree"].get_params()["max_depth"] == 5
    assert models["Decision Tree"].get_params()["min_samples_leaf"] == 2
    assert models["Decision Tree"].get_params()["random_state"] == 42
    assert models["Random Forest"].get_params()["n_estimators"] == 500
    assert models["Random Forest"].get_params()["max_features"] == "log2"
    assert models["Random Forest"].get_params()["random_state"] == 42
    assert models["Softmax Regression"].learning_rate == 0.1
    assert models["Softmax Regression"].l2_strength == 0.01


def test_summarize_fold_scores_uses_fold_mean_and_sample_std():
    scores = pd.DataFrame(
        {
            "model": ["A", "A", "B", "B"],
            "accuracy": [0.8, 1.0, 0.6, 0.8],
            "macro_f1": [0.7, 0.9, 0.5, 0.7],
        }
    )

    summary = summarize_fold_scores(scores).set_index("model")

    assert summary.loc["A", "accuracy_mean"] == 0.9
    assert np.isclose(summary.loc["A", "accuracy_std"], np.sqrt(0.02))
    assert summary.loc["A", "accuracy_min"] == 0.8
    assert summary.loc["A", "accuracy_max"] == 1.0
    assert summary.loc["A", "macro_f1_mean"] == 0.8
    assert summary.loc["A", "folds"] == 2


def test_run_repeated_grouped_cv_saves_one_prediction_per_row(tmp_path):
    rows = []
    labels = ["Baseball", "Basketball", "Soccer"]
    for student_id in range(1, 11):
        for label_index, label in enumerate(labels):
            rows.append(
                make_row(
                    student_id,
                    label,
                    2 + label_index + student_id % 3,
                    f"{label} anthem {student_id}",
                )
            )
    data = pd.DataFrame(rows)

    result = run_repeated_grouped_cv(
        data,
        base_dir=CODE_DIR,
        output_dir=tmp_path,
        repeats=1,
        n_splits=2,
        seeds=[123],
        model_names=["Decision Tree"],
    )

    assert result["fold_scores"].shape[0] == 2
    predictions = result["predictions"]
    assert predictions.shape[0] == 30
    assert sorted(predictions["row_index"].tolist()) == list(range(30))
    assert predictions.groupby("student_id")["fold"].nunique().eq(1).all()
    assert set(predictions["true_label"]) == set(labels)
    assert (tmp_path / "fold_scores.csv").is_file()
    assert (tmp_path / "score_summary.csv").is_file()
    assert (tmp_path / "out_of_fold_predictions.csv").is_file()
    assert (tmp_path / "aggregate_confusion_matrices.csv").is_file()
    assert (tmp_path / "aggregate_per_class.csv").is_file()


def test_model_error_overlap_distinguishes_shared_and_unique_errors():
    rows = []
    outcomes = [
        ("Baseball", "Baseball", "Baseball"),
        ("Baseball", "Soccer", "Baseball"),
        ("Basketball", "Basketball", "Soccer"),
        ("Soccer", "Baseball", "Baseball"),
        ("Soccer", "Baseball", "Basketball"),
    ]
    for row_index, (truth, rf_prediction, softmax_prediction) in enumerate(outcomes):
        for model, prediction in [
            ("Random Forest", rf_prediction),
            ("Softmax Regression", softmax_prediction),
        ]:
            rows.append(
                {
                    "repeat": 0,
                    "row_index": row_index,
                    "model": model,
                    "true_label": truth,
                    "predicted_label": prediction,
                    "correct": truth == prediction,
                }
            )

    overlap = build_model_error_overlap(pd.DataFrame(rows)).set_index("outcome")

    assert overlap["count"].to_dict() == {
        "both_correct": 1,
        "rf_only_correct": 1,
        "softmax_only_correct": 1,
        "both_wrong_same_prediction": 1,
        "both_wrong_different_predictions": 1,
    }
    assert overlap["proportion"].sum() == 1.0


def test_rf_soccer_error_analysis_summarizes_interpretable_raw_cues():
    raw = pd.DataFrame(
        [
            make_row(1, "Soccer", 8, "Waka Waka"),
            make_row(2, "Soccer", 4, "Take Me Out to the Ball Game"),
            make_row(3, "Soccer", 6, np.nan),
        ]
    )
    raw.loc[0, TEXT_COLS[1]] = "green"
    raw.loc[1, TEXT_COLS[1]] = "blue"
    predictions = pd.DataFrame(
        {
            "repeat": [0, 0, 0],
            "model": ["Random Forest"] * 3,
            "row_index": [0, 1, 2],
            "true_label": ["Soccer"] * 3,
            "predicted_label": ["Soccer", "Baseball", "Basketball"],
        }
    )

    summary, examples = build_rf_soccer_error_analysis(predictions, raw)
    summary = summary.set_index("outcome")

    assert summary.loc["Correct", "count"] == 1
    assert summary.loc["Predicted Baseball", "ease_mean"] == 4.0
    assert summary.loc["Correct", "song_has_waka_rate"] == 1.0
    assert summary.loc["Predicted Baseball", "song_has_take_me_out_rate"] == 1.0
    assert examples.shape[0] == 3

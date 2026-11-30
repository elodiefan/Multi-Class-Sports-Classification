from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from preprocessing import prepare_datasets, numeric_cols
from softmax_model import SoftmaxRegression


BASE = Path(__file__).resolve().parent
DATA = BASE / "csc311_project_training_202609.csv"
OUTPUT = BASE / "internal_test_results"
OUTPUT.mkdir(exist_ok=True)

LABELS = ["Baseball", "Basketball", "Soccer"]


def read_json(path):
    with open(BASE / path, encoding="utf-8") as f:
        return json.load(f)


def best_grid_row(path):
    df = pd.read_csv(BASE / path)
    df = df.sort_values(
        ["val_macro_f1", "val_accuracy"],
        ascending=[False, False],
        kind="stable",
    )
    return df.iloc[0]

df = pd.read_csv(DATA)

X_train_df, X_val_df, X_test_df, y_train, y_val, y_test = (
    prepare_datasets(df)
)

assert len(y_train) == 430
assert len(y_val) == 174
assert len(y_test) == 261

assert X_train_df.columns.equals(X_test_df.columns)

X_train = X_train_df.to_numpy(dtype=float)
X_test = X_test_df.to_numpy(dtype=float)

y_train = y_train.to_numpy()
y_test = y_test.to_numpy()

numeric_indices = [
    X_train_df.columns.get_loc(col)
    for col in numeric_cols
]

scaler = StandardScaler()

X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[:, numeric_indices] = scaler.fit_transform(
    X_train[:, numeric_indices]
)
X_test_scaled[:, numeric_indices] = scaler.transform(
    X_test[:, numeric_indices]
)


knn_info = read_json("knn_results/knn_run_info.json")

dt_info = read_json(
    "decision_tree_results/decision_tree_run_info.json"
)

softmax_row = best_grid_row(
    "softmax_results/softmax_grid_search_results.csv"
)

rf_params = {
    "n_estimators": 500,
    "max_depth": 8,
    "max_features": "log2",
    "min_samples_leaf": 1,
    "random_state": 42,
}

models = {
    "KNN": KNeighborsClassifier(
        n_neighbors=int(knn_info["best_k"]),
        metric=knn_info["best_metric"],
        weights=knn_info["best_weights"],
        algorithm="brute",
    ),

    "Decision Tree": DecisionTreeClassifier(
        **dt_info["best_parameters"]
    ),

    "Random Forest": RandomForestClassifier(
        **rf_params
    ),

    "Softmax Regression": SoftmaxRegression(
        learning_rate=float(softmax_row["learning_rate"]),
        l2_strength=float(softmax_row["l2_strength"]),
        max_iter=3000,
        tolerance=1e-6,
        patience=20,
    ),
}

rows = []

for name, model in models.items():

    if name in ("KNN", "Softmax Regression"):
        train_x = X_train_scaled
        test_x = X_test_scaled
    else:
        train_x = X_train
        test_x = X_test

    model.fit(train_x, y_train)
    predictions = model.predict(test_x)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test, predictions, average="macro", zero_division=0
    )

    rows.append({
        "model": name,
        "internal_test_accuracy": accuracy,
        "internal_test_macro_f1": macro_f1,
    })

    print(f"\n===== {name} =====")
    print(f"Accuracy: {accuracy:.4%}")
    print(f"Macro-F1: {macro_f1:.4%}")

    print(
        classification_report(
            y_test,
            predictions,
            labels=LABELS,
            zero_division=0,
        )
    )

    cm = confusion_matrix(
        y_test, predictions, labels=LABELS
    )

    print("Confusion Matrix:")
    print(cm)

    pd.DataFrame(
        cm, index=LABELS, columns=LABELS
    ).to_csv(
        OUTPUT / f"{name.lower().replace(' ', '_')}_confusion.csv"
    )


summary = pd.DataFrame(rows)
summary.to_csv(OUTPUT / "internal_test_summary.csv", index=False)

print("\n===== FINAL SUMMARY =====")
print(summary.to_string(index=False))
print("\nSaved results to:", OUTPUT)

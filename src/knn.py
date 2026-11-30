
"""CSC311 KNN experiments (Proposal Section 2.2 and 2.5).

32 configurations = 8 k values x 2 metrics x 2 voting schemes.
Uses the same student-ID split and train-fitted preprocessing as Softmax.
The held-out test set is never used to select or evaluate a model here.

Run: python3 knn.py
Dependencies: numpy, pandas, scikit-learn, matplotlib.
"""

from pathlib import Path
import hashlib
import json
import platform

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from preprocessing import numeric_cols, prepare_datasets


# --------------------------------------------------
# 1. Hyperparameter grid from our project proposal
# --------------------------------------------------

K_VALUES = [1, 3, 5, 7, 11, 15, 21, 31]
DISTANCE_METRICS = ["euclidean", "cosine"]
VOTING_SCHEMES = ["uniform", "distance"]

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "csc311_project_training_202609.csv"
OUTPUT_DIR = PROJECT_DIR / "knn_results"


# --------------------------------------------------
# 2. Load data and apply training-only scaling
# --------------------------------------------------

def load_scaled_data():
    """Reuse preprocessing and scale numeric columns only."""

    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {DATA_PATH}. Put the dataset beside this script."
        )

    df = pd.read_csv(DATA_PATH)

    X_train_df, X_val_df, _, y_train, y_val, _ = prepare_datasets(df)

    if not X_train_df.columns.equals(X_val_df.columns):
        raise ValueError(
            "Training and validation columns/order do not match."
        )

    X_train = X_train_df.to_numpy(dtype=float, copy=True)
    X_val = X_val_df.to_numpy(dtype=float, copy=True)

    # Standardize only Ease, 3 Likert features and Payment.
    # Binary features remain 0/1.
    # TF-IDF features keep their existing L2 normalization.

    numeric_indices = [
        X_train_df.columns.get_loc(col)
        for col in numeric_cols
    ]

    scaler = StandardScaler()

    X_train[:, numeric_indices] = scaler.fit_transform(
        X_train[:, numeric_indices]
    )

    X_val[:, numeric_indices] = scaler.transform(
        X_val[:, numeric_indices]
    )

    if not np.isfinite(X_train).all() or not np.isfinite(X_val).all():
        raise ValueError(
            "A scaled feature matrix contains NaN or infinity."
        )

    print(f"Training shape:   {X_train.shape}")
    print(f"Validation shape: {X_val.shape}")
    print(f"Standardized columns: {numeric_cols}")
    print("Held-out test set: NOT used.\n")

    return (
        X_train,
        X_val,
        y_train.to_numpy(),
        y_val.to_numpy(),
    )


# --------------------------------------------------
# 3. Save confusion matrix as a figure
# --------------------------------------------------

def save_confusion_matrix_figure(matrix, labels, path):

    fig, ax = plt.subplots(figsize=(6.2, 5.2))

    ax.imshow(matrix, cmap="Blues")

    ax.set_xticks(
        range(len(labels)),
        labels,
        rotation=30,
        ha="right",
    )

    ax.set_yticks(range(len(labels)), labels)

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Best KNN: Validation Confusion Matrix")

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(
                j, i, str(matrix[i, j]),
                ha="center",
                va="center",
            )

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --------------------------------------------------
# 4. Plot Macro-F1 for all hyperparameter settings
# --------------------------------------------------

def save_comparison_plot(results, path):

    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    for metric in DISTANCE_METRICS:
        for weights in VOTING_SCHEMES:

            subset = results[
                (results["metric"] == metric)
                & (results["weights"] == weights)
                ].sort_values("k")

            ax.plot(
                subset["k"],
                subset["val_macro_f1"],
                marker="o",
                label=f"{metric}, {weights}",
            )

    ax.set_xticks(K_VALUES)
    ax.set_xlabel("Number of neighbors (k)")
    ax.set_ylabel("Validation Macro-F1")
    ax.set_title(
        "KNN Hyperparameter Comparison (32 Configurations)"
    )

    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --------------------------------------------------
# 5. Train and evaluate all 32 KNN configurations
# --------------------------------------------------

def main():

    X_train, X_val, y_train, y_val = load_scaled_data()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    classes = sorted(set(y_train) | set(y_val))

    results = []

    best_model = None
    best_config = None

    best_score = (-float("inf"), -float("inf"))

    trial = 0

    # The loop order matches our proposal.
    # On an exact tie in F1 and accuracy, the first
    # configuration in this order remains selected.

    for k in K_VALUES:
        for metric in DISTANCE_METRICS:
            for weights in VOTING_SCHEMES:

                trial += 1

                model = KNeighborsClassifier(
                    n_neighbors=k,
                    metric=metric,
                    weights=weights,
                    algorithm="brute",
                )

                # Fit using training data only.
                model.fit(X_train, y_train)

                # Evaluate on training and validation sets.
                train_pred = model.predict(X_train)
                val_pred = model.predict(X_val)

                train_f1 = f1_score(
                    y_train,
                    train_pred,
                    average="macro",
                    zero_division=0,
                )

                val_f1 = f1_score(
                    y_val,
                    val_pred,
                    average="macro",
                    zero_division=0,
                )

                train_acc = accuracy_score(
                    y_train,
                    train_pred,
                )

                val_acc = accuracy_score(
                    y_val,
                    val_pred,
                )

                results.append({
                    "trial": trial,
                    "k": k,
                    "metric": metric,
                    "weights": weights,
                    "train_macro_f1": float(train_f1),
                    "val_macro_f1": float(val_f1),
                    "train_accuracy": float(train_acc),
                    "val_accuracy": float(val_acc),
                })

                print(
                    f"[{trial:02d}/32] "
                    f"k={k:<2} "
                    f"metric={metric:<9} "
                    f"weights={weights:<8} "
                    f"Val Macro-F1={val_f1:.4f} "
                    f"Val Accuracy={val_acc:.4f}"
                )

                # First compare validation Macro-F1.
                # If tied, compare validation accuracy.
                # If both tie, keep the earlier configuration.
                if (val_f1, val_acc) > best_score:

                    best_score = (val_f1, val_acc)
                    best_model = model
                    best_config = (k, metric, weights)

    # --------------------------------------------------
    # 6. Save full grid-search results
    # --------------------------------------------------

    results_df = pd.DataFrame(results)

    ranked = results_df.sort_values(
        by=["val_macro_f1", "val_accuracy"],
        ascending=[False, False],
        kind="stable",
    )

    ranked.to_csv(
        OUTPUT_DIR / "knn_grid_search_results.csv",
        index=False,
        )

    k, metric, weights = best_config
    best_row = ranked.iloc[0]

    print("\n=== BEST KNN CONFIGURATION ===")

    print(f"k:                   {k}")
    print(f"Distance metric:     {metric}")
    print(f"Voting scheme:       {weights}")
    print(
        f"Validation Macro-F1: "
        f"{best_row['val_macro_f1']:.6f}"
    )
    print(
        f"Validation Accuracy: "
        f"{best_row['val_accuracy']:.6f}"
    )
    print(
        f"Training Macro-F1:   "
        f"{best_row['train_macro_f1']:.6f}"
    )

    # --------------------------------------------------
    # 7. Detailed evaluation for the best KNN model
    # --------------------------------------------------

    val_pred = best_model.predict(X_val)

    report = classification_report(
        y_val,
        val_pred,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_val,
        val_pred,
        labels=classes,
    )

    # Per-class Precision, Recall, F1 and Support
    per_class = pd.DataFrame([
        {
            "class": label,
            "precision": report[label]["precision"],
            "recall": report[label]["recall"],
            "f1": report[label]["f1-score"],
            "support": int(report[label]["support"]),
        }
        for label in classes
    ])

    per_class.to_csv(
        OUTPUT_DIR / "knn_validation_per_class.csv",
        index=False,
        )

    # Save confusion matrix as CSV
    confusion_df = pd.DataFrame(
        matrix,
        index=classes,
        columns=classes,
    )

    confusion_df.index.name = "True / Predicted"

    confusion_df.to_csv(
        OUTPUT_DIR / "knn_validation_confusion_matrix.csv"
    )

    # Save confusion matrix image
    save_confusion_matrix_figure(
        matrix,
        classes,
        OUTPUT_DIR / "knn_validation_confusion_matrix.png",
        )

    # Save hyperparameter comparison figure
    save_comparison_plot(
        results_df,
        OUTPUT_DIR / "knn_hyperparameter_comparison.png",
        )

    # --------------------------------------------------
    # 8. Save experiment environment and metadata
    # --------------------------------------------------

    metadata = {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "sklearn_version": sklearn.__version__,
        "training_rows": len(y_train),
        "validation_rows": len(y_val),
        "input_features": int(X_train.shape[1]),
        "csv_sha256": hashlib.sha256(
            DATA_PATH.read_bytes()
        ).hexdigest(),
        "best_k": k,
        "best_metric": metric,
        "best_weights": weights,
        "val_macro_f1": float(best_row["val_macro_f1"]),
        "val_accuracy": float(best_row["val_accuracy"]),
        "test_set_evaluated": False,
    }

    (OUTPUT_DIR / "knn_run_info.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
        )

    # --------------------------------------------------
    # 9. Print final validation results
    # --------------------------------------------------

    print("\n=== BEST KNN: VALIDATION DETAILS ===")

    print(
        per_class.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nConfusion Matrix (rows=true, columns=predicted)")
    print(f"class_order = {classes}")
    print(matrix)

    print(f"\nSaved results and plots to: {OUTPUT_DIR}")
    print("Held-out TEST SET was NOT evaluated.")


if __name__ == "__main__":
    main()

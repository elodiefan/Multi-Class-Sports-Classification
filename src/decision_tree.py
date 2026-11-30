"""CSC311 Decision Tree experiments — Proposal Sections 2.3 and 2.5.

Run: python decision_tree.py

Requires the team's preprocessing.py and csc311_project_training_202609.csv
in the same directory. Uses ONLY the training split for fitting and the
validation split for model selection. The held-out test split is not evaluated.

Hyperparameter grid: 5 max_depth x 4 min_samples_leaf x 2 criterion
= 40 configurations, in the exact order specified in the proposal.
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
from sklearn.tree import DecisionTreeClassifier

from preprocessing import prepare_datasets


# Hyperparameter ranges and order from our submitted proposal.
MAX_DEPTHS = [3, 5, 8, 12, None]
MIN_SAMPLES_LEAF = [1, 2, 5, 10]
CRITERIA = ["gini", "log_loss"]

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "csc311_project_training_202609.csv"
OUTPUT_DIR = PROJECT_DIR / "decision_tree_results"


def load_data():
    """Use the shared train-fitted preprocessing; no scaling for trees."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {DATA_PATH}. Place the training CSV next to this script."
        )

    df = pd.read_csv(DATA_PATH)
    # Intentionally discard the held-out test matrices and labels.
    X_train_df, X_val_df, _, y_train, y_val, _ = prepare_datasets(df)

    if not X_train_df.columns.equals(X_val_df.columns):
        raise ValueError("Training/validation feature columns differ or are reordered.")
    if X_train_df.shape[1] != X_val_df.shape[1]:
        raise ValueError("Training/validation feature counts differ.")
    if X_train_df.isna().any().any() or X_val_df.isna().any().any():
        raise ValueError("Missing values remain after shared preprocessing.")

    X_train = X_train_df.to_numpy(dtype=float, copy=True)
    X_val = X_val_df.to_numpy(dtype=float, copy=True)
    if not (np.isfinite(X_train).all() and np.isfinite(X_val).all()):
        raise ValueError("Feature matrices contain infinite or non-numeric values.")

    y_train_arr, y_val_arr = y_train.to_numpy(), y_val.to_numpy()
    print(f"Training: {X_train.shape} | Validation: {X_val.shape}")
    print("Scaling: none (as specified for tree-based models).")
    print("Held-out test set: NOT used.\n")
    return X_train, X_val, y_train_arr, y_val_arr, X_train_df.columns


def run_grid_search(X_train, X_val, y_train, y_val):
    """Fit the 40 proposed models and return the best validation model.

    First maximize validation Macro-F1, then validation accuracy.
    An exact tie retains the first model in the declared grid order.
    """
    results = []
    best_model = None
    best_score = (-float("inf"), -float("inf"))
    best_parameters = None
    trial = 0

    for max_depth in MAX_DEPTHS:
        for min_samples_leaf in MIN_SAMPLES_LEAF:
            for criterion in CRITERIA:
                trial += 1
                model = DecisionTreeClassifier(
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    criterion=criterion,
                    random_state=42,
                )
                model.fit(X_train, y_train)
                train_pred = model.predict(X_train)
                val_pred = model.predict(X_val)

                train_macro_f1 = f1_score(
                    y_train, train_pred, average="macro", zero_division=0
                )
                val_macro_f1 = f1_score(
                    y_val, val_pred, average="macro", zero_division=0
                )
                train_accuracy = accuracy_score(y_train, train_pred)
                val_accuracy = accuracy_score(y_val, val_pred)

                results.append({
                    "trial": trial,
                    "max_depth": max_depth,
                    "min_samples_leaf": min_samples_leaf,
                    "criterion": criterion,
                    "train_macro_f1": float(train_macro_f1),
                    "val_macro_f1": float(val_macro_f1),
                    "train_accuracy": float(train_accuracy),
                    "val_accuracy": float(val_accuracy),
                    "actual_depth": int(model.get_depth()),
                    "n_leaves": int(model.get_n_leaves()),
                })

                print(
                    f"[{trial:02d}/40] max_depth={str(max_depth):<4} "
                    f"min_samples_leaf={min_samples_leaf:<2} "
                    f"criterion={criterion:<8} "
                    f"Val Macro-F1={val_macro_f1:.4f} "
                    f"Val Accuracy={val_accuracy:.4f}"
                )

                score = (val_macro_f1, val_accuracy)
                if score > best_score:
                    best_score = score
                    best_model = model
                    best_parameters = {
                        "max_depth": max_depth,
                        "min_samples_leaf": min_samples_leaf,
                        "criterion": criterion,
                    }

    if trial != 40 or best_model is None:
        raise RuntimeError("Unexpected number of configurations or no best model.")
    return pd.DataFrame(results), best_model, best_parameters


def save_confusion_matrix_figure(cm, labels, destination):
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Best Decision Tree: Validation Confusion Matrix")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def save_tuning_plot(results_df, destination):
    """Show generalization as maximum tree depth increases."""
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    for criterion in CRITERIA:
        for min_leaf in MIN_SAMPLES_LEAF:
            subset = results_df[
                (results_df["criterion"] == criterion)
                & (results_df["min_samples_leaf"] == min_leaf)
            ]
            ax.plot(
                range(len(MAX_DEPTHS)),
                subset["val_macro_f1"].to_numpy(),
                marker="o",
                label=f"{criterion}, min_leaf={min_leaf}",
            )
    ax.set_xticks(range(len(MAX_DEPTHS)), [str(depth) for depth in MAX_DEPTHS])
    ax.set_xlabel("Maximum depth (None = unrestricted)")
    ax.set_ylabel("Validation Macro-F1")
    ax.set_title("Decision Tree Hyperparameter Search (40 Configurations)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def save_feature_importance(model, feature_names, destination_csv, destination_png):
    importances = pd.DataFrame({
        "feature": list(feature_names),
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False, kind="stable")
    importances.to_csv(destination_csv, index=False)

    top = importances[importances["importance"] > 0].head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.6))
    if top.empty:
        ax.text(0.5, 0.5, "No informative splits", ha="center", va="center")
        ax.set_axis_off()
    else:
        # Shorten very long free-text feature names only in this figure.
        labels = [name if len(name) <= 65 else name[:62] + "..." for name in top["feature"]]
        ax.barh(labels, top["importance"])
        ax.set_xlabel("Feature importance (total impurity decrease)")
    ax.set_title("Best Decision Tree: Top Features")
    fig.tight_layout()
    fig.savefig(destination_png, dpi=160)
    plt.close(fig)


def main():
    X_train, X_val, y_train, y_val, feature_names = load_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results_df, best_model, best_params = run_grid_search(
        X_train, X_val, y_train, y_val
    )

    ranked = results_df.sort_values(
        ["val_macro_f1", "val_accuracy"],
        ascending=[False, False],
        kind="stable",  # stable ties preserve the proposal's parameter order
    )
    ranked.to_csv(OUTPUT_DIR / "decision_tree_grid_search_results.csv", index=False)
    best_row = ranked.iloc[0]

    classes = list(best_model.classes_)
    val_pred = best_model.predict(X_val)
    report = classification_report(
        y_val, val_pred, labels=classes, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_val, val_pred, labels=classes)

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
    per_class.to_csv(OUTPUT_DIR / "decision_tree_validation_per_class.csv", index=False)

    cm_df = pd.DataFrame(cm, index=classes, columns=classes)
    cm_df.index.name = "True / Predicted"
    cm_df.to_csv(OUTPUT_DIR / "decision_tree_validation_confusion_matrix.csv")

    save_confusion_matrix_figure(
        cm, classes, OUTPUT_DIR / "decision_tree_validation_confusion_matrix.png"
    )
    save_tuning_plot(results_df, OUTPUT_DIR / "decision_tree_hyperparameter_comparison.png")
    save_feature_importance(
        best_model, feature_names,
        OUTPUT_DIR / "decision_tree_feature_importances.csv",
        OUTPUT_DIR / "decision_tree_feature_importances.png",
    )

    metadata = {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "sklearn_version": sklearn.__version__,
        "training_rows": int(len(y_train)),
        "validation_rows": int(len(y_val)),
        "input_features": int(X_train.shape[1]),
        "training_csv_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
        "best_parameters": best_params,
        "val_macro_f1": float(best_row["val_macro_f1"]),
        "val_accuracy": float(best_row["val_accuracy"]),
        "train_macro_f1": float(best_row["train_macro_f1"]),
        "tree_depth": int(best_model.get_depth()),
        "n_leaves": int(best_model.get_n_leaves()),
        "test_set_evaluated": False,
    }
    (OUTPUT_DIR / "decision_tree_run_info.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\n=== BEST DECISION TREE CONFIGURATION ===")
    print("Parameters:", best_params)
    print(f"Validation Macro-F1: {best_row['val_macro_f1']:.6f}")
    print(f"Validation Accuracy: {best_row['val_accuracy']:.6f}")
    print(f"Training Macro-F1:   {best_row['train_macro_f1']:.6f}")
    print(f"Actual tree depth:   {best_model.get_depth()}")
    print(f"Number of leaves:    {best_model.get_n_leaves()}")
    print("\n=== PER-CLASS VALIDATION METRICS ===")
    print(per_class.to_string(index=False))
    print("\nConfusion Matrix (rows=true, columns=predicted)")
    print(cm_df)
    print(f"\nSaved results and plots to: {OUTPUT_DIR}")
    print("Held-out TEST SET was NOT evaluated.")


if __name__ == "__main__":
    main()

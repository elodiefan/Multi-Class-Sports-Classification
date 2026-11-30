"""CSC311 Random Forest experiments — Proposal Sections 2.3 and 2.5.

Run: python random_forest.py

Requires preprocessing.py and csc311_project_training_202609.csv in the same
folder. Fit on the training partition, select on validation, and NEVER use the
held-out local test set in this experiment.

Hyperparameter grid: 2 n_estimators x 4 max_depth x 3 max_features
                     x 3 min_samples_leaf = 72 configurations.
"""

from pathlib import Path
import argparse
import hashlib
import json
import platform

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from boundary_selection import select_ordered_knee
from preprocessing import prepare_datasets


N_ESTIMATORS = [200, 500]
MAX_DEPTHS = [8, 16, 32, None]
MAX_FEATURES = ["sqrt", "log2", 0.3]
MIN_SAMPLES_LEAF = [1, 2, 5]
RANDOM_STATE = 42

BOUNDARY_N_ESTIMATORS = [200, 500, 1000, 2000, 3000]
BOUNDARY_MAX_DEPTHS = [4, 6, 8, 16, 32, None]
BOUNDARY_FIXED_N_ESTIMATORS = 500
BOUNDARY_FIXED_MAX_DEPTH = 8
BOUNDARY_FIXED_MAX_FEATURES = "log2"
BOUNDARY_FIXED_MIN_SAMPLES_LEAF = 1

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "csc311_project_training_202609.csv"
OUTPUT_DIR = PROJECT_DIR / "random_forest_results"


def load_data():
    """Use shared preprocessing but NO extra scaling for random forests."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {DATA_PATH}. Put the CSV beside random_forest.py."
        )
    df = pd.read_csv(DATA_PATH)
    X_train_df, X_val_df, _, y_train, y_val, _ = prepare_datasets(df)

    if not X_train_df.columns.equals(X_val_df.columns):
        raise ValueError("Training and validation columns/order do not match.")
    X_train = X_train_df.to_numpy(dtype=float, copy=True)
    X_val = X_val_df.to_numpy(dtype=float, copy=True)
    if not np.isfinite(X_train).all() or not np.isfinite(X_val).all():
        raise ValueError("Missing or nonfinite values in preprocessed features.")
    print(f"Training: {X_train.shape}; validation: {X_val.shape}")
    print("Scaling: none, per Proposal Section 2.3")
    print("Held-out test set: NOT used.\n")
    return X_train, X_val, y_train.to_numpy(), y_val.to_numpy(), X_train_df.columns


def run_grid_search(X_train, X_val, y_train, y_val):
    """Try all 72 configurations in Proposal order and return best validation model.

    Select by validation Macro-F1, then accuracy. Exact ties keep the first
    configuration encountered in the declared grid-order.
    """
    rows = []
    best_model = None
    best_params = None
    best_score = (-float("inf"), -float("inf"))
    trial = 0
    for n_estimators in N_ESTIMATORS:
        for max_depth in MAX_DEPTHS:
            for max_features in MAX_FEATURES:
                for min_samples_leaf in MIN_SAMPLES_LEAF:
                    trial += 1
                    model = RandomForestClassifier(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        max_features=max_features,
                        min_samples_leaf=min_samples_leaf,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    )
                    model.fit(X_train, y_train)
                    train_pred = model.predict(X_train)
                    val_pred = model.predict(X_val)
                    train_f1 = f1_score(y_train, train_pred, average="macro", zero_division=0)
                    val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)
                    train_acc = accuracy_score(y_train, train_pred)
                    val_acc = accuracy_score(y_val, val_pred)
                    rows.append({
                        "trial": trial,
                        "n_estimators": n_estimators,
                        "max_depth": max_depth,
                        "max_features": max_features,
                        "min_samples_leaf": min_samples_leaf,
                        "train_macro_f1": float(train_f1),
                        "val_macro_f1": float(val_f1),
                        "train_accuracy": float(train_acc),
                        "val_accuracy": float(val_acc),
                    })
                    print(
                        f"[{trial:02d}/72] trees={n_estimators:<3} "
                        f"depth={str(max_depth):<4} "
                        f"max_features={str(max_features):<4} "
                        f"min_leaf={min_samples_leaf} "
                        f"Val Macro-F1={val_f1:.4f} Val Accuracy={val_acc:.4f}",
                        flush=True,
                    )
                    score = (val_f1, val_acc)
                    if score > best_score:
                        best_score = score
                        best_model = model
                        best_params = {
                            "n_estimators": n_estimators,
                            "max_depth": max_depth,
                            "max_features": max_features,
                            "min_samples_leaf": min_samples_leaf,
                            "random_state": RANDOM_STATE,
                        }
    if trial != 72 or best_model is None:
        raise RuntimeError("Random Forest search did not complete 72 configurations.")
    return pd.DataFrame(rows), best_model, best_params


def evaluate_boundary_search(
    X_train,
    X_val,
    y_train,
    y_val,
    tree_counts=BOUNDARY_N_ESTIMATORS,
    depths=BOUNDARY_MAX_DEPTHS,
    fixed_tree_count=BOUNDARY_FIXED_N_ESTIMATORS,
    fixed_depth=BOUNDARY_FIXED_MAX_DEPTH,
):
    """Evaluate one-dimensional Random Forest boundary curves on validation."""
    rows = []

    def evaluate(parameter, parameter_value, n_estimators, max_depth):
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            max_features=BOUNDARY_FIXED_MAX_FEATURES,
            min_samples_leaf=BOUNDARY_FIXED_MIN_SAMPLES_LEAF,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)
        rows.append(
            {
                "parameter": parameter,
                "parameter_value": (
                    "None" if parameter_value is None else parameter_value
                ),
                "n_estimators": n_estimators,
                "max_depth": "None" if max_depth is None else max_depth,
                "max_features": BOUNDARY_FIXED_MAX_FEATURES,
                "min_samples_leaf": BOUNDARY_FIXED_MIN_SAMPLES_LEAF,
                "train_macro_f1": float(
                    f1_score(
                        y_train, train_pred, average="macro", zero_division=0
                    )
                ),
                "val_macro_f1": float(
                    f1_score(
                        y_val, val_pred, average="macro", zero_division=0
                    )
                ),
                "train_accuracy": float(accuracy_score(y_train, train_pred)),
                "val_accuracy": float(accuracy_score(y_val, val_pred)),
            }
        )

    for tree_count in tree_counts:
        evaluate("n_estimators", tree_count, tree_count, fixed_depth)
    for depth in depths:
        evaluate("max_depth", depth, fixed_tree_count, depth)

    tree_rows = [row for row in rows if row["parameter"] == "n_estimators"]
    depth_rows = [row for row in rows if row["parameter"] == "max_depth"]
    adopted = {
        "n_estimators": select_ordered_knee(
            list(tree_counts), [row["val_macro_f1"] for row in tree_rows]
        ),
        "max_depth": select_ordered_knee(
            list(depths), [row["val_macro_f1"] for row in depth_rows]
        ),
        "max_features": BOUNDARY_FIXED_MAX_FEATURES,
        "min_samples_leaf": BOUNDARY_FIXED_MIN_SAMPLES_LEAF,
    }
    return {"rows": rows, "adopted": adopted}


def save_boundary_results(result, output_dir=OUTPUT_DIR):
    """Save boundary rows without overwriting the original grid-search CSV."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "random_forest_boundary_search.csv"
    pd.DataFrame(result["rows"]).to_csv(path, index=False)
    return path


def run_boundary_search(save_results=True, output_dir=OUTPUT_DIR):
    """Load the shared split, run boundary checks, and optionally save them."""
    X_train, X_val, y_train, y_val, _ = load_data()
    result = evaluate_boundary_search(X_train, X_val, y_train, y_val)
    if save_results:
        result["output_path"] = str(save_boundary_results(result, output_dir))
    return result


def print_boundary_summary(result):
    print("\n=== RANDOM FOREST BOUNDARY CHECKS ===")
    print(pd.DataFrame(result["rows"]).to_string(index=False))
    print("Adopted boundary values:", result["adopted"])


def save_confusion_plot(cm, labels, path):
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Best Random Forest: Validation Confusion Matrix")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_hyperparameter_plot(results, path):
    """At each depth, visualize best Macro-F1 over other parameters for each forest size."""
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for trees in N_ESTIMATORS:
        subset = results[results["n_estimators"] == trees]
        best_by_depth = [
            subset[subset["max_depth"].isna()]["val_macro_f1"].max()
            if depth is None else
            subset[subset["max_depth"] == depth]["val_macro_f1"].max()
            for depth in MAX_DEPTHS
        ]
        ax.plot(range(len(MAX_DEPTHS)), best_by_depth, marker="o", label=f"{trees} trees")
    ax.set_xticks(range(len(MAX_DEPTHS)), [str(d) for d in MAX_DEPTHS])
    ax.set_xlabel("Maximum depth (None = unrestricted)")
    ax.set_ylabel("Best validation Macro-F1 at this depth")
    ax.set_title("Random Forest Tuning (best over max_features & min_samples_leaf)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_feature_importances(model, feature_names, csv_path, png_path):
    values = pd.DataFrame({
        "feature": list(feature_names),
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False, kind="stable")
    values.to_csv(csv_path, index=False)
    top = values[values["importance"] > 0].head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    if top.empty:
        ax.text(0.5, 0.5, "No important features found", ha="center", va="center")
        ax.set_axis_off()
    else:
        ax.barh([s[:62] + "..." if len(s) > 65 else s for s in top["feature"]], top["importance"])
        ax.set_xlabel("Impurity-based feature importance")
    ax.set_title("Best Random Forest: Top 15 Features")
    fig.tight_layout()
    fig.savefig(png_path, dpi=160)
    plt.close(fig)


def main():
    X_train, X_val, y_train, y_val, feature_names = load_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results, best_model, params = run_grid_search(X_train, X_val, y_train, y_val)
    ranked = results.sort_values(
        ["val_macro_f1", "val_accuracy"], ascending=[False, False], kind="stable"
    )
    ranked.to_csv(OUTPUT_DIR / "random_forest_grid_search_results.csv", index=False)
    best_row = ranked.iloc[0]

    classes = list(best_model.classes_)
    val_pred = best_model.predict(X_val)
    cm = confusion_matrix(y_val, val_pred, labels=classes)
    report = classification_report(
        y_val, val_pred, labels=classes, output_dict=True, zero_division=0
    )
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
    per_class.to_csv(OUTPUT_DIR / "random_forest_validation_per_class.csv", index=False)
    cm_df = pd.DataFrame(cm, index=classes, columns=classes)
    cm_df.index.name = "True / Predicted"
    cm_df.to_csv(OUTPUT_DIR / "random_forest_validation_confusion_matrix.csv")
    save_confusion_plot(cm, classes, OUTPUT_DIR / "random_forest_validation_confusion_matrix.png")
    save_hyperparameter_plot(results, OUTPUT_DIR / "random_forest_hyperparameter_comparison.png")
    save_feature_importances(
        best_model, feature_names,
        OUTPUT_DIR / "random_forest_feature_importances.csv",
        OUTPUT_DIR / "random_forest_feature_importances.png",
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
        "best_parameters": params,
        "train_macro_f1": float(best_row["train_macro_f1"]),
        "val_macro_f1": float(best_row["val_macro_f1"]),
        "val_accuracy": float(best_row["val_accuracy"]),
        "test_set_evaluated": False,
    }
    (OUTPUT_DIR / "random_forest_run_info.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("\n=== BEST RANDOM FOREST CONFIGURATION ===")
    print("Parameters:", params)
    print(f"Validation Macro-F1: {best_row['val_macro_f1']:.6f}")
    print(f"Validation Accuracy: {best_row['val_accuracy']:.6f}")
    print(f"Training Macro-F1: {best_row['train_macro_f1']:.6f}")
    print("\n=== PER-CLASS VALIDATION METRICS ===")
    print(per_class.to_string(index=False))
    print("\nConfusion Matrix (rows=true, columns=predicted)")
    print(cm_df)
    print(f"\nSaved results and plots to {OUTPUT_DIR}")
    print("Held-out TEST SET was NOT evaluated.")


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--boundary-search",
        action="store_true",
        help="run only the validation boundary checks",
    )
    arguments = parser.parse_args()
    if arguments.boundary_search:
        print_boundary_summary(run_boundary_search())
    else:
        main()


if __name__ == "__main__":
    cli()

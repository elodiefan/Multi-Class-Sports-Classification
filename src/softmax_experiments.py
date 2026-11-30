
"""CSC311 Softmax Regression: scaling, validation grid search, and reporting.

Works with softmax_model.py and preprocessing.py.
The held-out test set is NOT used for training, tuning, or reporting here.
"""

from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from boundary_selection import select_first_max
from preprocessing import numeric_cols, prepare_datasets
from softmax_model import SoftmaxRegression

# Proposal: 5 learning rates x 6 L2 strengths = 30 configurations.
LEARNING_RATES = [0.001, 0.003, 0.01, 0.03, 0.1]
L2_STRENGTHS = [0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
MAX_ITER = 3000
TOLERANCE = 1e-6
PATIENCE = 20

BOUNDARY_LEARNING_RATES = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
BOUNDARY_FIXED_L2_STRENGTH = 0.01

# File paths relative to this script.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "csc311_project_training_202609.csv"
OUTPUT_DIR = PROJECT_DIR / "softmax_results"


def load_scaled_data():
    """Fit the scaler on training data, then transform validation."""

    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Cannot find {DATA_PATH}. Put the CSV next to this script."
        )

    data = pd.read_csv(DATA_PATH)

    # Use existing preprocessing.
    X_train, X_val, _, y_train, y_val, _ = prepare_datasets(data)

    if not X_train.columns.equals(X_val.columns):
        raise ValueError("Training/validation feature columns do not match.")

    # Convert feature matrices into float arrays.
    train_array = X_train.to_numpy(dtype=float, copy=True)
    val_array = X_val.to_numpy(dtype=float, copy=True)

    # Only standardize Ease, three Likert features, and Payment.
    # Binary and TF-IDF features remain unchanged.
    numeric_indices = [
        X_train.columns.get_loc(col) for col in numeric_cols
    ]

    scaler = StandardScaler()

    # Fit on training data ONLY to avoid data leakage.
    train_array[:, numeric_indices] = scaler.fit_transform(
        train_array[:, numeric_indices]
    )

    # Apply the SAME scaler to validation data.
    val_array[:, numeric_indices] = scaler.transform(
        val_array[:, numeric_indices]
    )

    if not (
            np.isfinite(train_array).all()
            and np.isfinite(val_array).all()
    ):
        raise ValueError("Scaled features contain NaN or infinity.")

    print(f"Training shape:   {train_array.shape}")
    print(f"Validation shape: {val_array.shape}")
    print(f"Standardized columns: {numeric_cols}")
    print("Test set: not used in this experiment.\n")

    return (
        train_array,
        val_array,
        y_train.to_numpy(),
        y_val.to_numpy(),
    )


def evaluate_boundary_search(
    X_train,
    X_val,
    y_train,
    y_val,
    learning_rates=BOUNDARY_LEARNING_RATES,
    l2_strength=BOUNDARY_FIXED_L2_STRENGTH,
    max_iter=MAX_ITER,
    tolerance=TOLERANCE,
    patience=PATIENCE,
):
    """Evaluate the extended learning-rate curve on validation only."""
    rows = []
    for learning_rate in learning_rates:
        model = SoftmaxRegression(
            learning_rate=learning_rate,
            l2_strength=l2_strength,
            max_iter=max_iter,
            tolerance=tolerance,
            patience=patience,
        )
        model.fit(X_train, y_train, verbose=False)
        train_metrics = model.evaluate(
            X_train,
            y_train,
            split_name="Training",
            print_results=False,
        )
        val_metrics = model.evaluate(
            X_val,
            y_val,
            split_name="Validation",
            print_results=False,
        )
        rows.append(
            {
                "learning_rate": learning_rate,
                "l2_strength": l2_strength,
                "train_macro_f1": train_metrics["macro_f1"],
                "val_macro_f1": val_metrics["macro_f1"],
                "train_accuracy": train_metrics["accuracy"],
                "val_accuracy": val_metrics["accuracy"],
                "iterations": model.n_iter_,
                "stopping_reason": model.stopping_reason_,
                "final_training_loss": float(model.loss_history_[-1]),
            }
        )

    adopted_rate = select_first_max(
        list(learning_rates), [row["val_macro_f1"] for row in rows]
    )
    return {
        "rows": rows,
        "adopted": {
            "learning_rate": adopted_rate,
            "l2_strength": l2_strength,
        },
    }


def save_boundary_results(result, output_dir=OUTPUT_DIR):
    """Save boundary rows without overwriting the original grid-search CSV."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "softmax_boundary_search.csv"
    pd.DataFrame(result["rows"]).to_csv(path, index=False)
    return path


def run_boundary_search(save_results=True, output_dir=OUTPUT_DIR):
    """Load the scaled split, run rate checks, and optionally save them."""
    X_train, X_val, y_train, y_val = load_scaled_data()
    result = evaluate_boundary_search(X_train, X_val, y_train, y_val)
    if save_results:
        result["output_path"] = str(save_boundary_results(result, output_dir))
    return result


def print_boundary_summary(result):
    print("\n=== SOFTMAX LEARNING-RATE BOUNDARY CHECK ===")
    print(pd.DataFrame(result["rows"]).to_string(index=False))
    print("Adopted boundary values:", result["adopted"])


def main():

    # Step 1: Load and scale data.
    X_train, X_val, y_train, y_val = load_scaled_data()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_list = []
    best_model = None
    best_score = (-float("inf"), -float("inf"))

    trial = 0

    # Step 2: Grid search over all 30 combinations.
    for learning_rate in LEARNING_RATES:
        for l2_strength in L2_STRENGTHS:

            trial += 1

            # Create a NEW Softmax model for each combination.
            model = SoftmaxRegression(
                learning_rate=learning_rate,
                l2_strength=l2_strength,
                max_iter=MAX_ITER,
                tolerance=TOLERANCE,
                patience=PATIENCE,
            )

            # Train on the training set.
            model.fit(X_train, y_train, verbose=False)

            # Evaluate training performance for comparison.
            train_metrics = model.evaluate(
                X_train,
                y_train,
                split_name="Training",
                print_results=False,
            )

            # Evaluate validation performance for tuning.
            val_metrics = model.evaluate(
                X_val,
                y_val,
                split_name="Validation",
                print_results=False,
            )

            # Step 3: Record this configuration's results.
            results_list.append({
                "trial": trial,
                "learning_rate": learning_rate,
                "l2_strength": l2_strength,
                "train_macro_f1": train_metrics["macro_f1"],
                "val_macro_f1": val_metrics["macro_f1"],
                "train_accuracy": train_metrics["accuracy"],
                "val_accuracy": val_metrics["accuracy"],
                "iterations": model.n_iter_,
                "stopping_reason": model.stopping_reason_,
                "final_training_loss": float(model.loss_history_[-1]),
            })

            print(
                f"[{trial:02d}/30] "
                f"lr={learning_rate:<6g} "
                f"L2={l2_strength:<7g} "
                f"Val Macro-F1={val_metrics['macro_f1']:.4f} "
                f"Val Accuracy={val_metrics['accuracy']:.4f}"
            )

            # Step 4: Select the best model.
            # Highest Macro-F1 wins. Accuracy breaks ties.
            # Exact ties keep the first configuration.
            score = (
                val_metrics["macro_f1"],
                val_metrics["accuracy"],
            )

            if score > best_score:
                best_score = score
                best_model = model

    # Step 5: Rank all configurations.
    results_df = pd.DataFrame(results_list)

    results_df = results_df.sort_values(
        by=["val_macro_f1", "val_accuracy"],
        ascending=[False, False],
        kind="stable",
    )

    # Save the complete grid search results.
    results_df.to_csv(
        OUTPUT_DIR / "softmax_grid_search_results.csv",
        index=False,
        )

    best = results_df.iloc[0]

    print("\n=== BEST SOFTMAX CONFIGURATION ===")
    print(f"Learning rate:       {best['learning_rate']}")
    print(f"L2 strength:         {best['l2_strength']}")
    print(f"Validation Macro-F1: {best['val_macro_f1']:.4f}")
    print(f"Validation Accuracy: {best['val_accuracy']:.4f}")
    print(f"Training Macro-F1:   {best['train_macro_f1']:.4f}")
    print(f"Iterations:          {int(best['iterations'])}")
    print(f"Stopping reason:     {best['stopping_reason']}")

    # Step 6: Detailed validation results for the best model.
    print("\n=== BEST MODEL: VALIDATION DETAILS ===")

    best_validation = best_model.evaluate(
        X_val,
        y_val,
        split_name="Validation",
        print_results=True,
    )

    labels = [str(label) for label in best_validation["classes"]]

    # Save the confusion matrix.
    confusion = pd.DataFrame(
        best_validation["confusion_matrix"],
        index=labels,
        columns=labels,
    )

    confusion.index.name = "True / Predicted"

    confusion.to_csv(
        OUTPUT_DIR / "softmax_validation_confusion_matrix.csv"
    )

    # Save precision, recall, and F1 for each sport.
    per_class_rows = [
        {
            "class": str(label),
            **best_validation["per_class"][label],
        }
        for label in best_validation["classes"]
    ]

    pd.DataFrame(per_class_rows).to_csv(
        OUTPUT_DIR / "softmax_validation_per_class.csv",
        index=False,
        )

    # Step 7: Plot the best model's training loss.
    plt.figure(figsize=(7, 4))
    plt.plot(best_model.loss_history_)
    plt.xlabel("Gradient-descent iteration")
    plt.ylabel("Training loss (cross-entropy + L2)")
    plt.title("Best Softmax Model: Training Loss")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "softmax_training_loss.png",
        dpi=160,
        )
    plt.close()

    # Step 8: Plot the validation confusion matrix.
    cm = best_validation["confusion_matrix"]

    plt.figure(figsize=(6, 5))
    plt.imshow(cm)

    plt.xticks(
        range(len(labels)),
        labels,
        rotation=30,
        ha="right",
    )
    plt.yticks(range(len(labels)), labels)

    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.title("Best Softmax Model: Validation Confusion Matrix")

    for i in range(len(labels)):
        for j in range(len(labels)):
            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
            )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "softmax_validation_confusion_matrix.png",
        dpi=160,
        )
    plt.close()

    print(f"\nSaved results and figures to: {OUTPUT_DIR}")
    print("Held-out TEST SET was not evaluated.")


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--boundary-search",
        action="store_true",
        help="run only the validation learning-rate boundary check",
    )
    arguments = parser.parse_args()
    if arguments.boundary_search:
        print_boundary_summary(run_boundary_search())
    else:
        main()


if __name__ == "__main__":
    cli()

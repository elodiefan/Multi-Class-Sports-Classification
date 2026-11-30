"""Compare DT and RF using saved validation results only.

Run decision_tree.py, random_forest.py, and
random_forest.py --boundary-search before running this script.
The best RF is selected across the measured grid and boundary configurations.
The boundary recommendation is reported separately, not treated as the winner.
No training, internal-test evaluation, or pred.py modification occurs here.
"""
import json
from pathlib import Path

import pandas as pd
from boundary_selection import select_ordered_knee

HERE = Path(__file__).resolve().parent
DT_PATH = HERE / "decision_tree_results" / "decision_tree_run_info.json"
RF_DIR = HERE / "random_forest_results"
RF_PATH = RF_DIR / "random_forest_run_info.json"
GRID_PATH = RF_DIR / "random_forest_grid_search_results.csv"
BOUNDARY_PATH = RF_DIR / "random_forest_boundary_search.csv"
OUT_DIR = HERE / "tree_family_results"
METRICS = ["val_macro_f1", "val_accuracy"]


def rank(df):
    return df.sort_values(METRICS, ascending=[False, False], kind="stable")


def depth_value(value):
    if pd.isna(value) or str(value).strip().lower() in {"", "none", "nan"}:
        return None
    return int(float(value))


def feature_value(value):
    return value if value in ("sqrt", "log2") else float(value)


def rf_key(row):
    return (int(row["n_estimators"]), depth_value(row["max_depth"]),
            feature_value(row["max_features"]), int(row["min_samples_leaf"]))


def rf_params(key, seed):
    return dict(zip(("n_estimators", "max_depth", "max_features", "min_samples_leaf"), key),
                random_state=seed)


def summary(model, row, params, source):
    return {
        "model": model,
        "source": source,
        "train_macro_f1": float(row["train_macro_f1"]),
        "val_macro_f1": float(row["val_macro_f1"]),
        "val_accuracy": float(row["val_accuracy"]),
        "best_parameters": json.dumps(params),
    }


def main():
    for path in (DT_PATH, RF_PATH, GRID_PATH, BOUNDARY_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run the DT grid, RF grid and RF boundary search first.")
    dt = json.loads(DT_PATH.read_text(encoding="utf-8"))
    rf = json.loads(RF_PATH.read_text(encoding="utf-8"))
    if dt["training_csv_sha256"] != rf["training_csv_sha256"]:
        raise ValueError("The two experiments used different source CSV files.")
    fields = ("training_rows", "validation_rows", "input_features")
    if tuple(dt[k] for k in fields) != tuple(rf[k] for k in fields):
        raise ValueError("Training/validation sizes or feature counts are inconsistent.")

    grid = pd.read_csv(GRID_PATH, keep_default_na=False)
    boundary = pd.read_csv(BOUNDARY_PATH, keep_default_na=False)
    grid["source"] = "grid search"
    boundary["source"] = "boundary search"
    if len(grid) != 72 or len(boundary) != 11:
        raise ValueError("Expected 72 grid rows and 11 boundary rows from the current V2 code.")
    seed = int(rf["best_parameters"]["random_state"])
    grid_best = rank(grid).iloc[0]
    if rf_key(grid_best) != rf_key(rf["best_parameters"]) or any(
        abs(float(grid_best[k]) - float(rf[k])) > 1e-9 for k in METRICS
    ):
        raise ValueError("RF grid CSV and run-info JSON disagree. Rerun the RF grid search.")

    # Deduplicate measured configurations; verify repeated configurations agree.
    observed = {}
    for _, row in pd.concat([grid, boundary], ignore_index=True).iterrows():
        key = rf_key(row)
        if key in observed:
            if any(abs(float(row[k]) - float(observed[key][k])) > 1e-9
                   for k in ["train_macro_f1", *METRICS]):
                raise ValueError(f"Inconsistent repeated RF configuration {key}; rerun both searches in the same environment.")
        else:
            observed[key] = row
    all_rf = rank(pd.DataFrame(list(observed.values())))
    rf_best = all_rf.iloc[0]

    # Reproduce V2's independent knee selections from the saved boundary rows.
    trees = boundary[boundary["parameter"] == "n_estimators"]
    depths = boundary[boundary["parameter"] == "max_depth"]
    if len(trees) != 5 or len(depths) != 6:
        raise ValueError("Unexpected RF boundary sweep sizes.")
    selected_trees = select_ordered_knee(trees["n_estimators"].astype(int).tolist(),
                                         trees["val_macro_f1"].tolist())
    selected_depth = select_ordered_knee([depth_value(v) for v in depths["max_depth"]],
                                         depths["val_macro_f1"].tolist())
    adopted_key = (selected_trees, selected_depth, feature_value(boundary.iloc[0]["max_features"]),
                   int(boundary.iloc[0]["min_samples_leaf"]))

    # Main comparison: compare the highest observed validation scores.
    comparison = pd.DataFrame([
        summary("Decision Tree", dt, dt["best_parameters"], "grid search"),
        summary("Random Forest", rf_best, rf_params(rf_key(rf_best), seed), rf_best["source"]),
    ])
    comparison["train_val_gap"] = comparison["train_macro_f1"] - comparison["val_macro_f1"]
    ranked = rank(comparison)
    winner = ranked.iloc[0]
    exact_tie = all(comparison.iloc[0][k] == comparison.iloc[1][k] for k in METRICS)

    # Separate candidates: no assumption that any candidate is the embedded pred.py model.
    candidates = []
    def add_candidate(name, key):
        if key in observed:
            row = summary("Random Forest", observed[key], rf_params(key, seed), observed[key]["source"])
            row["status"] = "evaluated"
        else:
            row = {"model": "Random Forest", "source": "not evaluated",
                   "best_parameters": json.dumps(rf_params(key, seed)),
                   "status": "requires separate validation"}
        candidates.append({"candidate": name, **row})

    add_candidate("Grid-search best", rf_key(grid_best))
    add_candidate("Best observed RF (grid + boundary)", rf_key(rf_best))
    add_candidate("Boundary recommendation", adopted_key)
    five_hundred = all_rf[all_rf["n_estimators"] == 500]
    if not five_hundred.empty:
        add_candidate("Best observed 500-tree RF", rf_key(five_hundred.iloc[0]))
    add_candidate("500 trees / depth 8 / sqrt / leaf 1", (500, 8, "sqrt", 1))
    add_candidate("500 trees / depth 8 / log2 / leaf 1", (500, 8, "log2", 1))
    candidate_table = pd.DataFrame(candidates)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(OUT_DIR / "tree_family_model_comparison.csv", index=False)
    candidate_table.to_csv(OUT_DIR / "random_forest_candidate_comparison.csv", index=False)
    (OUT_DIR / "tree_family_winner.json").write_text(
        json.dumps({
            "selected_model": winner["model"],
            "selected_parameters": json.loads(winner["best_parameters"]),
            "validation_macro_f1": float(winner["val_macro_f1"]),
            "validation_accuracy": float(winner["val_accuracy"]),
            "tie_on_f1_and_accuracy": exact_tie,
            "tie_policy": "Decision Tree retained on exact cross-model tie.",
            "rf_unique_configurations": len(observed),
            "test_set_evaluated": False,
            "deployment_model_verified": False,
        }, indent=2) + "\n", encoding="utf-8")
    print("\n=== TREE-BASED FAMILY COMPARISON (VALIDATION ONLY) ===")
    print(ranked.to_string(index=False))
    print(f"\nBest tree-based model: {winner['model']}")
    print(f"Best parameters: {winner['best_parameters']}")
    print(f"RF unique evaluated configurations: {len(observed)}")
    print("\n=== RF CANDIDATE COMPARISON ===")
    print(candidate_table.to_string(index=False))
    print("\nHeld-out test set: NOT evaluated. pred.py: NOT modified or verified.")


if __name__ == "__main__":
    main()

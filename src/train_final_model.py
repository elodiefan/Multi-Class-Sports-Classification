"""Refit a previously selected Random Forest on all labelled responses.

Run beside preprocessing.py, prediction_template.py, and authorized local training CSV.
Uses the team-selected 500-tree configuration; no hyperparameter search.
Optionally verify the selection against fixed_results/random_forest_summary.json.
The internal test split is evaluated before refitting, then included only
after the model and hyperparameters are locked. The verified predictor is
published as pred.py both here and at the assignment root. Refit metadata
and verification results are written to full_data_results/full_data_summary.json.
"""
import argparse
import base64
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import platform
import tempfile
import textwrap
import zlib

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from preprocessing import (
    normalize_missing, fit_tfidf_vectorizers, combine_features,
    numeric_cols, tfidf_cols, prepare_datasets, split_by_student,
)

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "csc311_project_training_202609.csv"
TEMPLATE = HERE / "prediction_template.py"
OUTPUT_PRED = HERE / "pred.py"
SUBMISSION_PRED = HERE.parent / "pred.py"
RESULTS_DIR = HERE / "full_data_results"
OUTPUT_SUMMARY = RESULTS_DIR / "full_data_summary.json"
LOCKED_PARAMS = dict(n_estimators=500, max_depth=8, max_features="log2",
                     min_samples_leaf=1, random_state=42)
PARAM_KEYS = {"n_estimators", "max_depth", "max_features", "min_samples_leaf", "random_state"}


def load_selection(path, data_hash):
    """Read either the fixed pipeline summary or the revised tree winner JSON."""
    record = json.loads(path.read_text(encoding="utf-8"))
    name = record.get("selected_model", record.get("display_name", "Random Forest"))
    if name != "Random Forest":
        raise ValueError("The selected model must be Random Forest.")
    params = record.get("selected_parameters", record.get("best_parameters"))
    if not isinstance(params, dict) or set(params) != PARAM_KEYS:
        raise ValueError("Selection JSON must contain the five locked RF parameters.")
    # The compare-tree winner lacks a source hash; check its neighbouring RF metadata.
    provenance = record
    if "training_csv_sha256" not in provenance:
        meta = path.parent.parent / "random_forest_results" / "random_forest_run_info.json"
        if meta.is_file():
            provenance = json.loads(meta.read_text(encoding="utf-8"))
    if provenance.get("training_csv_sha256") != data_hash:
        raise ValueError("Missing or mismatched source CSV SHA256; verify the saved selection.")
    return params, record


def new_model(params):
    return RandomForestClassifier(**params, n_jobs=-1)


def metrics(model, X, y):
    pred = model.predict(X)
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y, pred, labels=model.classes_).tolist()}


def evaluate_before_merge(raw, params):
    """Evaluate the locked configuration BEFORE the held-out rows enter training."""
    Xtr, Xva, Xte, ytr, yva, yte = prepare_datasets(raw)
    model = new_model(params)
    model.fit(Xtr.to_numpy(dtype=float), ytr.to_numpy())
    return {"class_order": model.classes_.tolist(),
            "split_rows": {"training": len(ytr), "validation": len(yva), "internal_test": len(yte)},
            "training": metrics(model, Xtr.to_numpy(dtype=float), ytr),
            "validation": metrics(model, Xva.to_numpy(dtype=float), yva),
            "internal_test": metrics(model, Xte.to_numpy(dtype=float), yte)}


def select_refit_rows(raw):
    """Return all labelled responses after model selection is complete."""
    return raw.copy()


def publish_pred(candidate):
    """Publish one verified predictor payload to both submission locations."""
    payload = candidate.read_bytes()
    destinations = (OUTPUT_PRED, SUBMISSION_PRED)
    for destination in destinations:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
    return destinations


def fit_full_data(raw, params):
    """Refit every learned feature and the locked model on the supplied rows."""
    feature_cols = raw.columns.drop(["id", "label"])
    clean = normalize_missing(raw).dropna(subset=feature_cols, how="all").copy()
    if clean["label"].isna().any():
        raise ValueError("Final refit data contains a missing label.")
    vectorizers = fit_tfidf_vectorizers(clean)
    features = combine_features(clean, vectorizers)
    medians = features[numeric_cols].median()
    features[numeric_cols] = features[numeric_cols].fillna(medians)
    x = features.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite features after final-refit preprocessing.")
    model = new_model(params)
    model.fit(x, clean["label"].to_numpy())
    state = {"feature_columns": features.columns.tolist(),
             "train_medians": {k: float(v) for k, v in medians.items()},
             "tfidf": [{"source_column": col,
                        "terms": vectorizers[col].get_feature_names_out().tolist(),
                        "vocabulary": {k: int(v) for k, v in vectorizers[col].vocabulary_.items()},
                        "idf": vectorizers[col].idf_.tolist()} for col in tfidf_cols]}
    return clean, features, medians, vectorizers, model, state


def encode_forest(model):
    """Serialize the exact node arrays expected by the team's NumPy inference code."""
    arrays = {k: [] for k in ("children_left", "children_right", "feature", "threshold", "class_probs")}
    offsets = [0]
    for estimator in model.estimators_:
        tree = estimator.tree_
        base = offsets[-1]
        for key in ("children_left", "children_right"):
            children = getattr(tree, key)
            arrays[key].append(np.where(children >= 0, children + base, -1).astype(np.int32))
        arrays["feature"].append(tree.feature.astype(np.int32))
        arrays["threshold"].append(tree.threshold.astype(np.float64))
        values = tree.value[:, 0, :].astype(np.float64)
        sums = values.sum(axis=1, keepdims=True)
        arrays["class_probs"].append(np.divide(values, sums, out=np.zeros_like(values), where=sums != 0))
        offsets.append(base + tree.node_count)
    payload = {k: np.concatenate(v, axis=0) for k, v in arrays.items()}
    payload["offsets"] = np.asarray(offsets, dtype=np.int32)
    payload["classes"] = np.asarray(model.classes_, dtype=str)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **payload)
    return base64.b85encode(buffer.getvalue()).decode("ascii")


def assignment(name, encoded):
    return name + " = (\n" + "".join("    " + repr(s) + ",\n" for s in textwrap.wrap(encoded, width=120, break_on_hyphens=False)) + ")\n"


def export_pred(template, state, model, path):
    source = template.read_text(encoding="utf-8")
    begin, end = "# BEGIN EMBEDDED PARAMETERS", "# END EMBEDDED PARAMETERS"
    if source.count(begin) != 1 or source.count(end) != 1 or source.index(begin) >= source.index(end):
        raise ValueError("Unexpected pred.py template; embedded parameter markers are missing or invalid.")
    encoded_state = base64.b85encode(zlib.compress(json.dumps(state, allow_nan=False).encode("utf-8"), 9)).decode("ascii")
    replacement = begin + "\n" + assignment("_EMBEDDED_RF", encode_forest(model)) + "\n" + assignment("_EMBEDDED_PREPROCESSOR", encoded_state)
    source = source[:source.index(begin)] + replacement + source[source.index(end):]
    compile(source, str(path), "exec")
    path.write_text(source, encoding="utf-8")
    if path.stat().st_size > 10_000_000:
        raise ValueError("Exported pred.py exceeds 10 MB.")


def verify_export(path, raw, model, medians, vectorizers, columns, state):
    """Check feature parity and exact label parity on the final-refit rows.

    This is an engineering check on seen data, NOT an independent test estimate.
    """
    spec = importlib.util.spec_from_file_location("generated_prediction", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory() as tmp:
        filename = Path(tmp) / "unlabelled.csv"
        raw.drop(columns=["id", "label"]).to_csv(filename, index=False)
        inputs = pd.read_csv(filename)
        expected = combine_features(normalize_missing(inputs), vectorizers)
        expected[numeric_cols] = expected[numeric_cols].fillna(medians)
        expected = expected.reindex(columns=columns).to_numpy(dtype=float)
        actual = module._transform(inputs, state)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
        labels = model.predict(expected).tolist()
        predicted = module.predict_all(str(filename))
        if predicted != labels:
            raise ValueError(f"Exported predictions differ from sklearn on {sum(a != b for a,b in zip(predicted, labels))} rows.")
        inputs.iloc[:0].to_csv(filename, index=False)
        if module.predict_all(str(filename)) != []:
            raise ValueError("Empty CSV should return an empty list.")
    return {"rows_checked_without_id_or_label": len(raw), "feature_parity": True,
            "prediction_parity": True, "empty_csv_passed": True, "bytes": path.stat().st_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path,
                        help="Optional saved RF summary JSON to verify the locked 500-tree configuration.")
    args = parser.parse_args()
    data_hash = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    params = LOCKED_PARAMS.copy()
    record = {}
    selection_path = args.selection or (HERE / "fixed_results" / "random_forest_summary.json")
    if args.selection is not None or selection_path.is_file():
        saved_params, record = load_selection(selection_path.resolve(), data_hash)
        if saved_params != params:
            raise ValueError("Saved selection differs from the locked 500-tree configuration.")
    raw = pd.read_csv(DATA_PATH)
    print("Locked parameters:", params, flush=True)
    print("Evaluating locked configuration on original split before refit...", flush=True)
    before = evaluate_before_merge(raw, params)
    print("Pre-merge validation:", before["validation"], flush=True)
    print("Pre-merge internal test:", before["internal_test"], flush=True)
    saved = record.get("validation_macro_f1", record.get("metrics", {}).get("validation", {}).get("macro_f1"))
    if saved is not None and abs(float(saved) - before["validation"]["macro_f1"]) > 1e-9:
        print("WARNING: Validation score differs from saved selection. Check environment; no retuning is performed.", flush=True)
    train_mask, val_mask, test_mask = split_by_student(raw["id"])
    refit_raw = select_refit_rows(raw)
    print("Refitting preprocessing and RF on all labelled responses...", flush=True)
    clean, features, medians, vectorizers, model, state = fit_full_data(refit_raw, params)
    # Verify in a temporary directory before publishing the standalone prediction script.
    with tempfile.TemporaryDirectory() as tmp:
        candidate = Path(tmp) / "pred.py"
        export_pred(TEMPLATE, state, model, candidate)
        checks = verify_export(candidate, refit_raw, model, medians, vectorizers, features.columns, state)
        publish_pred(candidate)
    report = {"model": "Random Forest", "locked_parameters": params,
              "selection_file": str(selection_path) if record else None,
              "selection_basis": "Team-selected 500-tree configuration, locked before refit", "training_csv_sha256": data_hash,
              "final_refit_scope": "all labelled responses after model selection; internal test evaluated before refit",
              "environment": {"python": platform.python_version(), "numpy": np.__version__,
                              "pandas": pd.__version__, "sklearn": sklearn.__version__},
              "raw_split_rows": {"training": int(train_mask.sum()), "validation": int(val_mask.sum()), "internal_test": int(test_mask.sum())},
              "refit_raw_rows": len(refit_raw), "refit_training_rows": len(clean),
              "excluded_internal_test_rows": 0,
              "internal_test_rows_added_after_evaluation": int(test_mask.sum()),
              "dropped_all_missing_refit_rows": len(refit_raw) - len(clean), "feature_count": features.shape[1],
              "class_counts": {str(k): int(v) for k,v in clean["label"].value_counts().items()},
              "pre_merge_evaluation": before,
              "refit_model_training_metrics": metrics(model, features.to_numpy(dtype=float), clean["label"]),
              "export_checks_not_independent_evaluation": checks,
              "independent_test_after_refit": False,
              "note": "The 88.51% internal-test estimate was computed before the final refit. Internal-test rows were never used for preprocessing, tuning, or model selection; they entered training only after the model and hyperparameters were locked."}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_SUMMARY.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Final refit: {len(clean)} usable rows from all {len(refit_raw)} labelled rows; {features.shape[1]} features.")
    print(f"Internal-test rows added only after evaluation: {int(test_mask.sum())} rows.")
    print("Export checks:", checks)
    print("Published prediction scripts:", OUTPUT_PRED, "and", SUBMISSION_PRED)
    print("Final-refit summary:", OUTPUT_SUMMARY)
    print("The reported internal-test score estimates the pre-refit pipeline, not the final all-data refit directly.")


if __name__ == "__main__":
    main()

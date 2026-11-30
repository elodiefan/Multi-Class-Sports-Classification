"""Run before publishing the curated public-source repository."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
IGNORE_NAMES = {".git", "__pycache__", ".pytest_cache", ".venv"}
BAD_SUFFIXES = {".csv", ".tsv", ".json", ".jsonl", ".parquet", ".xlsx", ".xls", ".npz", ".npy", ".pkl", ".pickle", ".joblib", ".onnx", ".pt", ".pth", ".pdf", ".zip", ".pyc", ".db"}
BAD_DIRS = {"__MACOSX", "data", "private", "full_data_results", "repeated_cv_results"}
ALLOWED_PNG = {"figures/rf_tuning_curve.png"}

problems = []
for path in ROOT.rglob("*"):
    rel = path.relative_to(ROOT)
    if any(part in IGNORE_NAMES for part in rel.parts):
        continue
    if path.is_dir():
        if path.name in BAD_DIRS or path.name.endswith("_results"):
            problems.append(str(rel) + " (restricted directory)")
        continue
    if path.suffix.lower() in BAD_SUFFIXES:
        problems.append(str(rel) + " (restricted file type)")
    if path.name in {"pred.py", "pred_full_data.py"} or "baseline" in path.name.lower() or "starter" in path.name.lower():
        problems.append(str(rel) + " (potential course/model artifact)")
    if path.suffix.lower() == ".png" and rel.as_posix() not in ALLOWED_PNG:
        problems.append(str(rel) + " (unreviewed image)")
    if path.suffix.lower() == ".py":
        text = path.read_text(encoding="utf-8")
        if any(line.strip() == "# BEGIN EMBEDDED PARAMETERS" for line in text.splitlines()) and path.name != "prediction_template.py":
            problems.append(str(rel) + " (embedded parameters)")
        if path.name == "prediction_template.py":
            if '_EMBEDDED_RF = ()' not in text or '_EMBEDDED_PREPROCESSOR = ""' not in text:
                problems.append(str(rel) + " (template appears fitted)")

if problems:
    print("NOT SAFE TO RELEASE:\n" + "\n".join("  - " + issue for issue in problems))
    sys.exit(1)
print("PASS: no restricted file types, fitted predictor, or unreviewed images found.")
print("NOTE: still review code ownership and course publication policies before publishing.")

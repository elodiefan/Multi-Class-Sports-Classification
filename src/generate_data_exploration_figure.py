"""Generate the Data Exploration figure from the training split only.

Place this script beside ``preprocessing.py`` and
``csc311_project_training_202609.csv``, then run it with Python. The
high-resolution PNG figure ``ease_by_class_boxplot.png`` is written beside
this script, regardless of the current working directory.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from preprocessing import EASE_COL, normalize_missing, split_by_student


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR / "csc311_project_training_202609.csv"
OUTPUT_PATH = SCRIPT_DIR / "ease_by_class_boxplot.png"


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Expected the dataset beside this script: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)
    train_mask, _, _ = split_by_student(df["id"])
    train = normalize_missing(df.loc[train_mask].copy())
    feature_cols = train.columns.drop(["id", "label"])
    train = train.dropna(subset=feature_cols, how="all").copy()
    train["ease"] = pd.to_numeric(train[EASE_COL], errors="coerce")

    class_order = ["Baseball", "Basketball", "Soccer"]
    values = [
        train.loc[train["label"] == label, "ease"].dropna().to_numpy()
        for label in class_order
    ]

    fig, ax = plt.subplots(figsize=(4.4, 2.75))
    box = ax.boxplot(
        values,
        tick_labels=class_order,
        widths=0.58,
        patch_artist=True,
        showmeans=True,
        meanprops={
            "marker": "D",
            "markerfacecolor": "white",
            "markeredgecolor": "#333333",
            "markersize": 4,
        },
        medianprops={"color": "#222222", "linewidth": 1.5},
        whiskerprops={"color": "#555555"},
        capprops={"color": "#555555"},
        flierprops={
            "marker": "o",
            "markerfacecolor": "none",
            "markeredgecolor": "#777777",
            "markersize": 3,
            "alpha": 0.7,
        },
    )

    colors = ["#0072B2", "#E69F00", "#009E73"]
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.72)
        patch.set_edgecolor("#333333")

    ax.set_ylabel("Ease rating (0-10)")
    ax.set_ylim(-0.25, 10.25)
    ax.set_yticks(range(0, 11, 2))
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.35)

    fig.savefig(
        OUTPUT_PATH,
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    print(f"Saved figure to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

"""Generate the Random Forest validation curves used in Section 3.

The high-resolution PNG is written beside this script, matching the output
layout used by generate_data_exploration_figure.py.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
INPUT = HERE / "random_forest_results" / "random_forest_boundary_search.csv"
OUTPUT = HERE / "rf_tuning_curve.png"


def load_rows():
    with INPUT.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    trees = [row for row in rows if row["parameter"] == "n_estimators"]
    depths = [row for row in rows if row["parameter"] == "max_depth"]
    return trees, depths


def draw_panel(ax, labels, scores, xlabel, selected_index):
    positions = list(range(len(labels)))
    ax.plot(positions, scores, color="#0072B2", linewidth=1.5, marker="o", markersize=4)
    ax.scatter(
        [positions[selected_index]], [scores[selected_index]],
        color="#D55E00", s=30, zorder=3,
    )
    ax.set_xticks(positions, labels)
    ax.set_xlabel(xlabel)
    ax.set_ylim(91.5, 95.3)
    ax.set_yticks([92, 93, 94, 95])
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():
    trees, depths = load_rows()
    tree_labels = [str(int(float(row["n_estimators"]))) for row in trees]
    tree_scores = [100 * float(row["val_macro_f1"]) for row in trees]
    depth_labels = [
        "None" if row["max_depth"] in ("", "None") else str(int(float(row["max_depth"])))
        for row in depths
    ]
    depth_scores = [100 * float(row["val_macro_f1"]) for row in depths]

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.25), sharey=True)
    draw_panel(axes[0], tree_labels, tree_scores, "Number of trees", selected_index=1)
    draw_panel(axes[1], depth_labels, depth_scores, "Maximum depth", selected_index=2)
    axes[0].set_ylabel("Validation Macro-F1 (%)")
    fig.tight_layout(pad=0.45, w_pad=1.25)
    fig.savefig(OUTPUT, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved figure to: {OUTPUT}")


if __name__ == "__main__":
    main()

"""Draw the two result figures shown in README.md from the scores saved in experiments/.

Run from the repository root:  python scripts/make_readme_figures.py
Reads only experiment scores (no survey data) and writes docs/figs/readme_*.png.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP, OUT = ROOT / "experiments", ROOT / "docs" / "figs"
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, GREY = "#2a78d6", "#b9b8b2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def accuracy_ladder():
    """Where the accuracy comes from: chance, one feature group at a time, all features, ensemble."""
    base = {}
    for row in csv.DictReader(open(EXP / "m5b_base_models.csv")):
        base[row["group"]] = max(base.get(row["group"], 0.0), float(row["CV"]))
    single = {r["model"]: float(r["CV accuracy (15 folds)"]) for r in csv.DictReader(open(EXP / "r1_valid_metrics.csv"))}
    ensemble = next(v for k, v in single.items() if k.startswith("Ensemble"))
    best_single = max(v for k, v in single.items() if not k.startswith("Ensemble"))
    rows = [("Chance (3 balanced classes)", 1 / 3, GREY),
            ("Numeric answers only", base["numeric"], GREY),
            ("Multi-select answers only", base["multi-select"], GREY),
            ("Free-text answers only", base["text"], GREY),
            ("Best single model, all features", best_single, GREY),
            ("Stacked ensemble (final model)", ensemble, BLUE)]
    fig, ax = plt.subplots(figsize=(9, 3.9))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], height=0.52, color=[r[2] for r in rows])
    for yi, (_, v, _) in zip(y, rows):
        ax.text(v + 0.012, yi, f"{v:.1%}", va="center", color=INK, fontsize=11,
                fontweight="bold" if yi == 0 else "normal")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("cross-validation accuracy (15 folds grouped by respondent)")
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Where the accuracy comes from", loc="left", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(OUT / "readme_accuracy_ladder.png", dpi=200)
    plt.close(fig)


def test_confusion():
    """Confusion matrix of the final model on the held-out test split (read once)."""
    r = json.load(open(EXP / "r3_test.json"))
    names = list(r["per_class"])
    m = np.array(r["confusion"])
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.imshow(m, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", [SURFACE, BLUE]), vmin=0, vmax=m.max())
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=17,
                    color="white" if m[i, j] > m.max() * 0.55 else INK, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(3), names)
    ax.set_yticks(range(3), names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-.5, 3), minor=True)
    ax.set_yticks(np.arange(-.5, 3), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=3)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.suptitle(f"Held-out test set: {r['test_accuracy']:.1%} accuracy", x=0.04, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.04, 0.9, f"{np.trace(m)} of {r['n_test']} responses correct, {r['n_test_students']} unseen respondents",
             ha="left", color=MUTED, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "readme_test_confusion.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    accuracy_ladder()
    test_confusion()
    print("wrote docs/figs/readme_accuracy_ladder.png and docs/figs/readme_test_confusion.png")

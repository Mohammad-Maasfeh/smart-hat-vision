"""
Overfitting, for the report and the slides: one figure that shows there is no overfitting, from the numbers of
23_overfitting.py (results/overfitting.json). One row per head (stairs, rooms), three panels:
  left:   train, cross-validation and test accuracy of DINOv2 + SVM (the app) next to Version C
  middle: the learning curves (train and test accuracy against the number of training photos)
  right:  the shuffled-labels test (balanced accuracy) against the chance line
-> results/overfitting_proof.png

Run after 23_overfitting.py: python scripts/3_evaluation/24_overfitting_figure.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")                                # draw to a file, no window
import matplotlib.pyplot as plt                      # noqa: E402

ROOT = Path(__file__).resolve().parents[2]          # project folder (scripts/<group>/ is 2 down)
INK, MUTED, SURFACE = "#2b2b2a", "#8a8987", "#fcfcfb"
COLOURS = {"DINOv2 SVM": "#2a78d6", "Version C": "#eb6834"}   # the validated palette's first two slots
NAMES = {"DINOv2 SVM": "DINOv2 + SVM (the app)", "Version C": "Version C (hand-made features)"}
HEADS = {"stairs": "stairs (up / down / none)", "place": "rooms (6 kinds)"}


def bars(ax, groups, values, ylabel, chance=None):
    """Grouped bars: one group per x label, one bar per model, the value written on top of each bar."""
    x = np.arange(len(groups))
    for i, (model, vals) in enumerate(values.items()):
        pos = x + (i - 0.5) * 0.38
        ax.bar(pos, vals, width=0.36, color=COLOURS[model], label=NAMES[model])
        for p, v in zip(pos, vals):
            ax.text(p, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=9, color=INK)
    if chance is not None:                           # the chance line goes into the legend (no label on the bars)
        ax.axhline(chance, color=MUTED, linestyle="--", linewidth=2, label=f"chance ({chance:.0f} %)")
    ax.set(xticks=x, xticklabels=groups, ylim=(0, 135 if chance is None else 110), yticks=range(0, 101, 20),
           ylabel=ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left" if chance is None else "upper right", fontsize=9, frameon=False)   # above the bars


if __name__ == "__main__":
    data = json.loads((ROOT / "results" / "overfitting.json").read_text())   # the numbers of 23_overfitting.py
    # quiet colours and one font size for the whole figure; 2 rows (stairs, rooms) of 3 panels
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": MUTED, "axes.edgecolor": MUTED, "figure.facecolor": SURFACE,
                         "axes.facecolor": SURFACE})
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    fig.suptitle("No overfitting: DINOv2 + SVM scores the same on photos it never saw as in cross-validation, "
                 "and falls to chance when the labels are shuffled", fontsize=13)
    for row, (head, title) in enumerate(HEADS.items()):
        models = {m: data[head][m] for m in COLOURS}   # the two models of this head, DINOv2 first

        # left: train / cross-validation / test accuracy
        groups = ["train", "cross-\nvalidation", "public\ntest", "QU test\n(new places)"]   # x labels
        keys = ["train", "cross-validation (all held-out)", "public test", "QU test"]   # their names in the JSON
        values = {m: [100 * r["a. train / cross-validation / test"][k] for k in keys] for m, r in models.items()}   # %
        bars(axes[row, 0], groups, values, "accuracy, %")
        axes[row, 0].set_title(f"{title}\ntrain vs. photos never used for training")

        # middle: learning curves (train dashed, test solid)
        ax = axes[row, 1]
        for m, r in models.items():
            curve = r["b. learning curve"]
            x = [c["photos"] for c in curve]        # number of training photos of each point
            ax.plot(x, [100 * c["train"] for c in curve], color=COLOURS[m], linestyle="--", marker="o",
                    markerfacecolor=SURFACE, linewidth=2, markersize=7, label=f"{NAMES[m]}: train")
            ax.plot(x, [100 * c["combined test"] for c in curve], color=COLOURS[m], marker="o", linewidth=2,
                    markersize=7, label=f"{NAMES[m]}: test")
        ax.set(title=f"{title}\nlearning curves (test = public + QU)",
               xlabel="training photos", ylabel="accuracy, %", ylim=(50, 102))
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=9, frameon=True, facecolor=SURFACE)

        # right: shuffled labels against chance
        # chance (1 / number of classes) is the same for both models, so it is read from one of them
        chance = 100 * models["DINOv2 SVM"]["c. shuffled labels"]["chance (balanced accuracy)"]
        values = {m: [100 * r["c. shuffled labels"][s]["balanced accuracy"] for s in ("public test", "QU test")]
                  for m, r in models.items()}
        bars(axes[row, 2], ["public test", "QU test"], values, "balanced accuracy, %", chance)
        axes[row, 2].set_title(f"{title}\ntrained on SHUFFLED labels: chance = no leak")
    fig.tight_layout()                              # no overlapping titles and labels
    fig.savefig(ROOT / "results" / "overfitting_proof.png", dpi=100)
    print("wrote results/overfitting_proof.png")

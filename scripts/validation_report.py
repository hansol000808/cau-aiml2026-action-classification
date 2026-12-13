import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from motion_model import LABELS
from p3_train_mlp import write_csv

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
NAMES = {"baseline": "Full body", "legs": "Legs only", "legs_knees": "Legs + knee flexion"}


def csv_rows(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize():
    summary = []
    for variant in NAMES:
        for file in sorted(RESULTS.glob(f"{variant}_seed*/summary.json")):
            result = json.loads(file.read_text(encoding="utf-8"))
            summary.append({
                **{key: result[key] for key in ("variant", "seed", "epoch", "val_loss", "correct_windows",
                                               "n_windows", "correct_videos", "n_videos")},
                **{v["label"] + "_correct": v["correct_windows"] for v in result["videos"]},
            })
    write_csv(RESULTS / "validation_comparison.csv", summary)
    return summary


def plot_confusions():
    fig, axes = plt.subplots(1, 3, figsize=(10.1, 3.5), layout="constrained")
    for ax, (variant, title) in zip(axes, NAMES.items()):
        matrix = np.zeros((3, 3), dtype=int)
        for row in csv_rows(RESULTS / f"{variant}_seed42" / "windows.csv"):
            matrix[LABELS.index(row["label"]), LABELS.index(row["prediction"])] += 1
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=12)
        ax.set(title=title, xlabel="Predicted action", xticks=[0, 1, 2], yticks=[0, 1, 2],
               xticklabels=["Lunge", "Side lift", "Squat"], yticklabels=["Lunge", "Side lift", "Squat"])
        for i, j in np.ndindex(matrix.shape):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=16,
                    color="white" if matrix[i, j] >= 7 else "#18354a")
    axes[0].set(ylabel="True action")
    fig.suptitle("Validation windows  |  3 held-out development clips, 28 windows", fontsize=13)
    fig.savefig(RESULTS / "validation_confusion.png", dpi=190)
    plt.close(fig)


def plot_losses():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7), sharex=True, sharey=True, layout="constrained")
    for ax, variant in zip(axes, ("baseline", "legs")):
        folder = RESULTS / f"{variant}_seed42"
        history = csv_rows(folder / "history.csv")
        epoch = [int(row["epoch"]) for row in history]
        best = json.loads((folder / "summary.json").read_text(encoding="utf-8"))["epoch"]
        for split, color in (("train", "#236584"), ("val", "#aa4a24")):
            ax.plot(epoch, [float(row[f"{split}_loss"]) for row in history], linewidth=2,
                    color=color, label={"train": "Training", "val": "Validation"}[split])
        ax.axvline(best, ls=":", linewidth=1.4, color="#454545", label=f"Selected epoch {best}")
        ax.set(xlabel="Epoch", title=NAMES[variant], xlim=(1, 30), ylim=(0, None))
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set(ylabel="Cross-entropy")
    fig.savefig(RESULTS / "validation_losses.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    summarize()
    plot_confusions()
    plot_losses()

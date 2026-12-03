import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

from p2_create_dataset import create_sequences
from p3_train_mlp import ActionMLP

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "data" / "processed" / "test"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
RESULT_DIR = ROOT / "results"
DISPLAY_NAMES = {"lunge": "Forward lunge", "side": "Side leg raise", "squat": "Squat"}


def predict_video(model, device, path):
    motion = np.load(path, allow_pickle=False)
    windows = create_sequences(motion)
    if len(windows) == 0:
        raise ValueError(f"{path.name}: fewer than 30 detected frames")

    inputs = torch.from_numpy(np.asarray(windows, dtype=np.float32)).to(device)
    with torch.no_grad():
        probabilities = torch.softmax(model(inputs), dim=1).mean(dim=0)
    label_id = probabilities.argmax().item()
    return motion, label_id, probabilities[label_id].item()


def save_results(matrix, label_names):
    RESULT_DIR.mkdir(exist_ok=True)
    total = int(matrix.sum())
    correct = int(matrix.trace())
    percentage = 100 * correct / total

    fig, ax = plt.subplots(figsize=(7, 2.5), layout="constrained")
    ax.barh([0], [100], color="#e8edf1")
    ax.barh([0], [percentage], color="#227b78")
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([])
    ax.set_xlabel("Accuracy (%)")
    ax.set_title(f"Independent test accuracy: {correct}/{total} videos ({percentage:.1f}%)")
    fig.savefig(RESULT_DIR / "accuracy.png", dpi=150)
    plt.close(fig)

    names = [DISPLAY_NAMES.get(name, name) for name in label_names]
    fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
    ax.set_xticks(range(len(names)), labels=names)
    ax.set_yticks(range(len(names)), labels=names)
    ax.set_xlabel("Predicted action")
    ax.set_ylabel("Actual action")
    ax.set_title(f"Confusion matrix ({total} independent test videos)")
    for row, col in np.ndindex(matrix.shape):
        count = int(matrix[row, col])
        color = "white" if count > matrix.max() / 2 else "black"
        ax.text(col, row, str(count), ha="center", va="center", color=color, fontsize=16)
    fig.savefig(RESULT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(f"Test accuracy: {correct}/{total} videos ({percentage:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the baseline MLP on held-out videos.")
    parser.add_argument("--view", type=Path, metavar="FILE.npy",
                        help="Show one processed video and its prediction in Viser.")
    args = parser.parse_args()

    with LABEL_PATH.open(encoding="utf-8") as file:
        labels = json.load(file)
    label_names = sorted(labels, key=labels.get)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ActionMLP(num_classes=len(labels)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    if args.view:
        sys.path.insert(0, str(ROOT))
        from utils.viser_test import PoseViser

        motion, prediction, score = predict_video(model, device, args.view)
        print(f"{args.view.name}: predicted={label_names[prediction]}, score={score:.4f}")
        viewer = PoseViser(fps=24)
        viewer.server.gui.add_text("Predicted action", initial_value=label_names[prediction], disabled=True)
        viewer.server.gui.add_number("Confidence", initial_value=score, disabled=True)
        viewer.play_sequence(motion)
        return

    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for actual in label_names:
        paths = sorted((TEST_DIR / actual).glob("*.npy"))
        if not paths:
            raise FileNotFoundError(f"No processed test videos in {TEST_DIR / actual}. Run p1_2 first.")
        for path in paths:
            _, prediction, score = predict_video(model, device, path)
            matrix[labels[actual], prediction] += 1
            print(f"{path.name}: actual={actual}, predicted={label_names[prediction]}, score={score:.4f}")
    save_results(matrix, label_names)


if __name__ == "__main__":
    main()

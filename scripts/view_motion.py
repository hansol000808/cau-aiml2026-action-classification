"""Play a processed test skeleton alongside the final model's window scores."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from motion_model import LABELS, load_model, predict_windows
from p1_2_post_processing import create_height_corrected_target, load_raw_keypoints, smooth_motion
from p2_create_dataset import SEQ_LENGTH


ROOT = Path(__file__).resolve().parents[1]
CHAINS = (
    (11, 12, 24, 23, 11), (11, 13, 15), (12, 14, 16),
    (23, 25, 27, 29, 31, 27), (24, 26, 28, 30, 32, 28),
)
COLORS = ("#33415c", "#34727c", "#a65635", "#34727c", "#a65635")
NAMES = {"side": "Side leg raise", "squat": "Squat", "lunge": "Forward lunge"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", nargs="?", help="Clip ID from test_manifest.csv or holdout_manifest.csv")
    parser.add_argument("--list", action="store_true", help="List the available clip IDs")
    parser.add_argument("--frame", type=int, default=0, help="First frame or frame to save")
    parser.add_argument("--save", type=Path, help="Save a PNG instead of playing the motion")
    parser.add_argument("--model", choices=["flip50", "legs", "baseline"], default="flip50")
    args = parser.parse_args()
    clips = {}
    for manifest in ("test_manifest.csv", "holdout_manifest.csv"):
        with (ROOT / "data" / manifest).open(encoding="utf-8-sig", newline="") as file:
            clips.update({row["clip_id"]: row for row in csv.DictReader(file)})
    if args.list:
        for name, row in clips.items():
            print(f"{name:<24} {row['group']:<18} {NAMES[row['label']]}")
        return
    if args.clip is None:
        args.clip = "personal_squat_oblique"
    if args.clip not in clips:
        parser.error("Unknown clip. Use --list for the available IDs.")
    clip = clips[args.clip]
    frames, raw = load_raw_keypoints(ROOT / clip["keypoints"])
    pose = create_height_corrected_target(smooth_motion(frames, raw))
    if not 0 <= args.frame < len(pose):
        parser.error(f"--frame must be between 0 and {len(pose) - 1}.")
    checkpoints = {"flip50": "experiments/flip50/flip50_seed42.pt",
                   "legs": "checkpoints/final.pt", "baseline": "checkpoints/baseline.pt"}
    torch.set_num_threads(1)
    model = load_model(ROOT / checkpoints[args.model])
    starts, scores = predict_windows(model, pose)
    if not len(starts):
        parser.error("The clip has no complete 30-frame window.")

    if args.save:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    fig = plt.figure(figsize=(9.5, 5.4), layout="constrained")
    panels = fig.add_gridspec(1, 2, width_ratios=[1.25, 1])
    ax = fig.add_subplot(panels[0], projection="3d")
    bar_ax = fig.add_subplot(panels[1])
    title = fig.suptitle(f"{args.model}   |   {args.clip}   |   Reference: {NAMES[clip['label']]}", fontsize=13)
    # Stored coordinates use y-up. Keep the same world axes and scale throughout.
    coords = pose[:, :, [0, 2, 1]]
    lo = coords.min(axis=(0, 1))
    hi = coords.max(axis=(0, 1))
    center = (lo + hi) / 2
    half = max(0.01, (hi - lo).max() * 0.56)
    for setter, value in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center):
        setter(value - half, value + half)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=12, azim=-69)
    ax.set(xlabel="x", ylabel="z", zlabel="height")
    ax.tick_params(labelsize=7)
    segments = [ax.plot([], [], [], "o-", lw=2.1, ms=3.4, color=c)[0] for c in COLORS]
    bars = bar_ax.barh([NAMES[c] for c in LABELS], np.zeros(len(LABELS)))
    bar_ax.set(xlim=(0, 1), xlabel="Window probability")
    bar_ax.invert_yaxis()
    whole = LABELS[int(scores.mean(axis=0, dtype=np.float64).argmax())]
    bar_ax.set_title(f"Whole clip: {NAMES[whole]}", fontsize=12)
    detail = bar_ax.text(0, -0.18, "", transform=bar_ax.transAxes, fontsize=9)
    fps = float(clip["fps"])
    centers = np.asarray(starts) + (SEQ_LENGTH - 1) / 2
    offset = float(clip["source_start_s"])

    def update(frame):
        for line, chain in zip(segments, CHAINS):
            line.set_data_3d(*coords[frame, list(chain)].T)
        window = int(np.argmin(abs(centers - frame)))
        probs = scores[window]
        prediction = LABELS[int(probs.argmax())]
        color = "#1f6573" if prediction == clip["label"] else "#b13527"
        for i, bar in enumerate(bars):
            bar.set_width(float(probs[i]))
            bar.set_color(color if i == int(probs.argmax()) else "#b9c4cc")
        start = int(starts[window])
        start_s, end_s = offset + start / fps, offset + (start + SEQ_LENGTH) / fps
        detail.set_color(color)
        detail.set_text(f"Window {window + 1}/{len(starts)}: {NAMES[prediction]} ({probs.max():.2%})\n"
                        f"Source: {start_s:.3f} - {end_s:.3f} s   |   Frame {frame}")
        return [*segments, *bars, detail, title]

    update(args.frame)
    if args.save:
        fig.savefig(args.save, dpi=150)
        print(detail.get_text())
    else:
        animation = FuncAnimation(fig, update, frames=range(args.frame, len(pose)),
                                  interval=1000 / fps, repeat=True, cache_frame_data=False)
        plt.show()
        del animation
    plt.close(fig)


if __name__ == "__main__":
    main()

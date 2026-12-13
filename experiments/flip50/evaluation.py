from collections import Counter
from pathlib import Path

import numpy as np

from motion_model import LABELS
from p2_create_dataset import SEQ_LENGTH, STRIDE
from p4_predict import write_csv


ROOT = Path(__file__).resolve().parents[2]
MODELS = ("baseline", "control", "flip50")


def summarize(videos, windows, folder, prefix=""):
    summary, confusion = [], []
    for model in MODELS:
        for unit, rows in [("video", videos), ("window", windows)]:
            for label in ("all", *LABELS):
                subset = [r for r in rows if r["model"] == model and
                          (label == "all" or r["label"] == label)]
                hits = sum(r["correct"] for r in subset)
                summary.append(dict(model=model, unit=unit, label=label, correct=hits,
                                    count=len(subset), accuracy=hits / len(subset)))
                if label == "all":
                    print(f"{model:8s} {hits}/{len(subset)} {unit}s")
                else:
                    counts = Counter(r["prediction"] for r in subset)
                    confusion.append(dict(model=model, unit=unit, actual=label,
                                          **{"pred_" + k: counts[k] for k in LABELS}))
    write_csv(folder / (prefix + "summary.csv"), summary)
    write_csv(folder / (prefix + "confusion.csv"), confusion)


def raw_measures(path):
    with np.load(path) as raw:
        pose = raw["data"][:, 2:5].reshape(-1, 33, 3)
    shoulders = pose[:, [11, 12]].mean(1)
    torso = np.linalg.norm(shoulders - pose[:, [23, 24]].mean(1), axis=-1)
    if np.any(torso <= 0):
        raise ValueError(f"Invalid torso length in {path}")
    face = (pose[:, 0, 0] - shoulders[:, 0]) / torso
    gap = np.abs(pose[:, 27, 1] - pose[:, 28, 1]) / torso
    knees = pose[:, 25:27]
    a = pose[:, 23:25] - knees
    b = pose[:, 27:29] - knees
    dot = (a * b).sum(2)
    cos = dot / (np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2))
    flex = 180 - np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return face, gap, flex.mean(axis=1)


def pose_tables(development, holdout, folder):
    angles, directions = [], []
    train = [r for r in development if r["split"] == "train"]
    for row in train + holdout:
        clip, label = row["clip_id"], row["label"]
        if row.get("split") == "train":
            path = ROOT / "data/raw_keypoints" / label / (clip + ".npz")
        else:
            path = ROOT / row["keypoints"]
        x, gap, knee = raw_measures(path)
        directions.append(dict(clip_id=clip, split=row.get("split", "new_holdout"), label=label,
                               nose_offset_median=float(np.median(x))))
        if row.get("split") == "train":
            continue
        for start in range(0, len(x) - SEQ_LENGTH + 1, STRIDE):
            section = slice(start, start + SEQ_LENGTH)
            angles.append(dict(clip_id=clip, label=label, window=start // STRIDE + 1,
                               start_frame=start, end_frame_exclusive=start + SEQ_LENGTH,
                               mean_knee_flexion_deg=float(knee[section].mean()),
                               mean_abs_ankle_height_gap_torsos=float(gap[section].mean())))
    write_csv(folder / "window_pose.csv", angles)
    write_csv(folder / "pose_direction.csv", directions)


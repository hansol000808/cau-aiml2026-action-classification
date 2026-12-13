import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def load_raw_keypoints(path):
    with np.load(path) as source:
        df = pd.DataFrame(source["data"], columns=["frame", "landmark", "x", "y", "z", "visibility"])
    df = df.sort_values(["frame", "landmark"])
    if df.empty or len(df) % 33:
        raise ValueError(f"Incomplete landmark data: {path}")

    frames = df["frame"].to_numpy().reshape(-1, 33)
    landmark_ids = df["landmark"].to_numpy().reshape(-1, 33)
    if not np.all(frames == frames[:, :1]) or not np.all(landmark_ids == np.arange(33)):
        raise ValueError(f"Expected 33 distinct landmarks per frame: {path}")
    motion = df[["x", "y", "z"]].to_numpy(dtype=np.float32).reshape(-1, 33, 3)
    if not np.isfinite(motion).all():
        raise ValueError(f"Invalid coordinates: {path}")
    return frames[:, 0], motion


def smooth_motion(frames, motion):
    smoothed = np.empty_like(motion)
    gaps = np.flatnonzero(np.diff(frames) != 1) + 1
    for indices in np.split(np.arange(len(motion)), gaps):
        padded = np.pad(motion[indices], ((2, 2), (0, 0), (0, 0)), mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, 5, axis=0)
        smoothed[indices] = windows.mean(axis=-1)
    return smoothed


def create_height_corrected_target(raw_seq):
    seq = raw_seq.copy()
    ground = np.minimum(seq[:, 31, 1], seq[:, 32, 1])
    seq[:, :, 1] = np.maximum(seq[:, :, 1] - ground[:, None], 0)
    return seq


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    selection = parser.parse_args().split
    for folder, split in [("raw_keypoints", "dev"), ("test_keypoints", "test")]:
        if selection not in ("all", split):
            continue
        paths = sorted((DATA_DIR / folder).glob("*/*.npz"))
        if not paths:
            raise FileNotFoundError(f"No keypoint files in {DATA_DIR / folder}")
        for path in paths:
            frames, motion = load_raw_keypoints(path)
            target = create_height_corrected_target(smooth_motion(frames, motion))
            out_dir = DATA_DIR / "processed" / split / path.parent.name
            out_dir.mkdir(parents=True, exist_ok=True)
            np.save(out_dir / (path.stem + ".npy"), target)
        print(f"{split}: {len(paths)} videos processed")


if __name__ == "__main__":
    main()

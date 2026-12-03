import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data" / "processed" / "dev"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42


def create_sequences(motion):
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")
    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    sequences = []
    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, 99))
    return sequences


def split_video_paths(paths, rng):
    paths = list(paths)
    if len(paths) < 2:
        raise ValueError("Each class needs at least two videos for train/validation splitting.")
    rng.shuffle(paths)
    n_val = min(max(1, round(len(paths) * VAL_RATIO)), len(paths) - 1)
    return paths[n_val:], paths[:n_val]


def build_dataset():
    rng = np.random.default_rng(SEED)
    class_dirs = sorted(p for p in INPUT_DIR.iterdir() if p.is_dir())
    if not class_dirs:
        raise RuntimeError(f"No class folders found: {INPUT_DIR}")
    labels = {class_dir.name: i for i, class_dir in enumerate(class_dirs)}

    inputs = {"train": [], "val": []}
    targets = {"train": [], "val": []}
    for class_dir in class_dirs:
        paths = sorted(class_dir.glob("*.npy"))
        train_paths, val_paths = split_video_paths(paths, rng)
        for split, selected_paths in [("train", train_paths), ("val", val_paths)]:
            for path in selected_paths:
                sequences = create_sequences(np.load(path))
                if not sequences:
                    raise ValueError(f"Fewer than {SEQ_LENGTH} frames: {path}")
                inputs[split].extend(sequences)
                targets[split].extend([labels[class_dir.name]] * len(sequences))
                print(f"{split:5s} {path.stem}: {len(sequences)} windows")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        X = np.asarray(inputs[split], dtype=np.float32)
        y = np.asarray(targets[split], dtype=np.int64)
        np.save(OUTPUT_DIR / f"X_{split}.npy", X)
        np.save(OUTPUT_DIR / f"y_{split}.npy", y)
        print(f"{split}: {X.shape}")
    with (OUTPUT_DIR / "labels.json").open("w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    build_dataset()

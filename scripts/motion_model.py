from pathlib import Path

import numpy as np
import torch
from torch import nn

from p2_create_dataset import SEQ_LENGTH, STRIDE

LABELS = ("lunge", "side", "squat")


def knee_flexion(poses, hip, knee, ankle):
    thigh = poses[:, :, hip] - poses[:, :, knee]
    shank = poses[:, :, ankle] - poses[:, :, knee]
    denominator = np.linalg.norm(thigh, axis=-1) * np.linalg.norm(shank, axis=-1)
    cosine = np.sum(thigh * shank, axis=-1) / np.maximum(denominator, 1e-8)
    angle = 1.0 - np.arccos(np.clip(cosine, -1.0, 1.0)) / np.pi
    return np.where(denominator > 1e-8, angle, 0)


def encode(windows, variant):
    """Build one feature vector per frame of a 30-frame sequence."""
    poses = np.asarray(windows, dtype=np.float32).reshape(-1, SEQ_LENGTH, 33, 3)
    if variant == "baseline":
        return poses.reshape(len(poses), SEQ_LENGTH, 99)
    if variant in ("legs", "legs_knees"):
        kept = poses.copy()
        kept[:, :, :23] = 0
        if variant == "legs_knees":
            # Reuse two masked columns so that the MLP and its initial weights are identical.
            kept[:, :, 0, 0] = knee_flexion(poses, 23, 25, 27)
            kept[:, :, 0, 1] = knee_flexion(poses, 24, 26, 28)
        return kept.reshape(len(poses), SEQ_LENGTH, 99)
    raise ValueError(f"Unknown inputs: {variant}")


class ActionMLP(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(SEQ_LENGTH * 99, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, len(LABELS)),
        )

    def forward(self, encoded_inputs):
        return self.network(encoded_inputs)


def load_model(checkpoint):
    saved = torch.load(Path(checkpoint), weights_only=True, map_location="cpu")
    if tuple(saved["labels"]) != LABELS:
        raise ValueError("Checkpoint classes do not match the project labels.")
    model = ActionMLP(saved["variant"])
    model.load_state_dict(saved["weights"])
    return model.eval()


def predict_windows(model, processed_motion):
    motion = np.asarray(processed_motion, dtype=np.float32)
    if motion.ndim != 3 or motion.shape[1:] != (33, 3) or not np.isfinite(motion).all():
        raise ValueError("Expected a finite motion array of shape (frames, 33, 3).")
    starts = np.arange(0, len(motion) - SEQ_LENGTH + 1, STRIDE, dtype=np.int64)
    if len(starts) == 0:
        raise ValueError(f"A clip must contain at least {SEQ_LENGTH} frames.")
    windows = np.stack([motion[i:i + SEQ_LENGTH] for i in starts])
    X = torch.from_numpy(encode(windows, model.variant))
    model.eval()
    with torch.inference_mode():
        scores = torch.cat([model(batch).softmax(dim=1) for batch in X.split(16)])
    return starts, scores.numpy()

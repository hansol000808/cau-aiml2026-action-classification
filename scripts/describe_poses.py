"""Measure pose differences in the recorded clips after model selection."""
import csv
from pathlib import Path

import numpy as np

from motion_model import knee_flexion
from p1_2_post_processing import load_raw_keypoints


ROOT = Path(__file__).resolve().parents[1]


def describe(path):
    _, pose = load_raw_keypoints(path)
    hip = pose[:, [23, 24]].mean(axis=1)
    shoulder = pose[:, [11, 12]].mean(axis=1)
    torso = np.linalg.norm(shoulder - hip, axis=1)
    if np.any(torso < 1e-6):
        raise ValueError(f"Degenerate torso scale: {path}")
    knee = 90 * (knee_flexion(pose[None], 23, 25, 27)[0] +
                 knee_flexion(pose[None], 24, 26, 28)[0])
    # Stored y increases upward. A positive difference means the left ankle is higher.
    height_gap = (pose[:, 27, 1] - pose[:, 28, 1]) / torso
    shoulder_dx = (pose[:, 0, 0] - shoulder[:, 0]) / torso
    return {
        "frames": len(pose),
        "knee_bend_p90_deg": float(np.percentile(knee, 90)),
        "knee_bend_peak_deg": float(np.max(knee)),
        "ankle_height_gap_p10_torsos": float(np.percentile(height_gap, 10)),
        "ankle_height_gap_p90_torsos": float(np.percentile(height_gap, 90)),
        "absolute_ankle_height_gap_p90_torsos": float(np.percentile(abs(height_gap), 90)),
        "nose_minus_shoulders_x_median_torsos": float(np.median(shoulder_dx)),
    }


def main():
    rows = []
    for filename, subset_column, folder in (("dev_manifest.csv", "split", "raw_keypoints"),
                                          ("test_manifest.csv", "group", "test_keypoints")):
        with (ROOT / "data" / filename).open(encoding="utf-8-sig", newline="") as stream:
            for item in csv.DictReader(stream):
                clip, label = item["clip_id"], item["label"]
                values = describe(ROOT / "data" / folder / label / (clip + ".npz"))
                rows.append({"clip_id": clip, "label": label, "group": item[subset_column],
                             **{key: round(v, 5) for key, v in values.items()}})
    output = ROOT / "results" / "test" / "pose_measures.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

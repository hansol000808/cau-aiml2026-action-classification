from pathlib import Path
from tempfile import NamedTemporaryFile
import csv
import json

import numpy as np
import torch

from motion_model import LABELS, load_model, predict_windows
from p1_2_post_processing import load_raw_keypoints, smooth_motion, create_height_corrected_target
from p2_create_dataset import SEQ_LENGTH

ROOT = Path(__file__).resolve().parent.parent


def write_csv(path, rows):
    with NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="",
                            dir=path.parent, delete=False) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
        temporary = Path(stream.name)
    temporary.replace(path)


def labelled_scores(probabilities):
    prediction = LABELS[int(np.argmax(probabilities))]
    return {"prediction": prediction,
            **{"p_" + name: float(value) for name, value in zip(LABELS, probabilities)}}


def main():
    selection = ROOT / "results" / "selection.json"
    if not selection.exists():
        raise FileNotFoundError("Select the final model from validation results first.")

    with (ROOT / "data" / "test_manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        clips = list(csv.DictReader(file))
    models = {role: load_model(ROOT / "checkpoints" / f"{role}.pt") for role in ("baseline", "final")}
    video_rows, window_rows = [], []
    torch.set_num_threads(1)
    for clip in clips:
        label = clip["label"]
        frames, motion = load_raw_keypoints(ROOT / clip["keypoints"])
        np.testing.assert_array_equal(frames, np.arange(int(clip["frames"])))
        processed = create_height_corrected_target(smooth_motion(frames, motion))
        fps, offset = float(clip["fps"]), float(clip["source_start_s"])
        for role, model in models.items():
            starts, probabilities = predict_windows(model, processed)
            common = {"clip_id": clip["clip_id"], "group": clip["group"], "model": role, "label": label}
            for start, scores in zip(starts, probabilities):
                end = int(start) + SEQ_LENGTH
                result = labelled_scores(scores)
                window_rows.append({**common, "start_frame": int(start), "end_frame_exclusive": end,
                                    "start_s": start / fps, "end_s": end / fps,
                                    "source_start_s": offset + start / fps,
                                    "source_end_s": offset + end / fps, **result,
                                    "correct": int(result["prediction"] == label)})
            result = labelled_scores(probabilities.mean(axis=0, dtype=np.float64))
            hits = int(np.sum(probabilities.argmax(axis=1) == LABELS.index(label)))
            video_rows.append({**common, "windows": len(starts), "correct_windows": hits,
                               **result, "correct": int(result["prediction"] == label)})

    out = ROOT / "results" / "test"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "videos.csv", video_rows)
    write_csv(out / "windows.csv", window_rows)
    groups = {}
    for group in sorted({clip["group"] for clip in clips}):
        groups[group] = {}
        for role in models:
            rows = [row for row in video_rows if row["group"] == group and row["model"] == role]
            correct = sum(row["correct"] for row in rows)
            groups[group][role] = {"correct_videos": correct, "videos": len(rows),
                                   "correct_windows": sum(row["correct_windows"] for row in rows),
                                   "windows": sum(row["windows"] for row in rows)}
            print(f"{group:18s} {role:9s} {correct}/{len(rows)} videos")
    (out / "summary.json").write_text(json.dumps(groups, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MIRROR_DATA = ROOT / "data" / "mirror_check"
CLIPS = ("personal_squat", "personal_squat_oblique", "personal_side", "personal_lunge")


def extract_mirrors(video_dir, clips):
    import cv2
    from p1_create_raw_keypoints import extract_3d_keypoints

    for clip_id in CLIPS:
        video = video_dir / f"{clip_id}.mp4"
        cap = cv2.VideoCapture(str(video))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or abs(fps - float(clips[clip_id]["fps"])) > 0.01 or frames != int(clips[clip_id]["frames"]):
                raise ValueError(f"Check fps and frame count against data/test_manifest.csv for {video}")
        finally:
            cap.release()
        extract_3d_keypoints(video, MIRROR_DATA / f"{clip_id}_mirrored.npz", mirror=True)


def compare(clips):
    import torch
    from motion_model import LABELS, load_model, predict_windows
    from p1_2_post_processing import create_height_corrected_target, load_raw_keypoints, smooth_motion
    from p2_create_dataset import SEQ_LENGTH
    from p4_predict import labelled_scores, write_csv

    checkpoint = ROOT / "checkpoints" / "final.pt"
    selection = json.loads((ROOT / "results" / "selection.json").read_text(encoding="utf-8"))
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != selection["released_checkpoint_sha256"]["final.pt"]:
        print("The weights in final.pt differ from the original run. Using the local model.")
    torch.set_num_threads(1)
    model = load_model(checkpoint)
    videos, windows = [], []
    for clip_id in CLIPS:
        clip = clips[clip_id]
        offset, fps = float(clip["source_start_s"]), float(clip["fps"])
        paths = (("original", ROOT / clip["keypoints"]), ("mirrored", MIRROR_DATA / f"{clip_id}_mirrored.npz"))
        for condition, path in paths:
            frames, motion = load_raw_keypoints(path)
            np.testing.assert_array_equal(frames, np.arange(int(clip["frames"])))
            processed = create_height_corrected_target(smooth_motion(frames, motion))
            starts, scores = predict_windows(model, processed)
            hits = int((scores.argmax(axis=1) == LABELS.index(clip["label"])).sum())
            common = {"clip": clip_id, "condition": condition}
            result = labelled_scores(scores.mean(axis=0, dtype=np.float64))
            videos.append({**common, "frames": len(frames), "windows": len(starts), "correct_windows": hits, **result})
            for start, score in zip(starts, scores):
                windows.append({**common, "start_frame": int(start), "source_start_s": offset + start / fps,
                                "source_end_s": offset + (start + SEQ_LENGTH) / fps, **labelled_scores(score)})
            print(f"{clip_id} {condition}: {result['prediction']}, {hits}/{len(starts)} correct windows")
    output = ROOT / "results" / "mirror_check"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "videos.csv", videos)
    write_csv(output / "windows.csv", windows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare original and mirrored personal clips with the legs MLP.")
    parser.add_argument("--extract", type=Path, metavar="VIDEO_DIR",
                        help="Rebuild mirrored landmarks from the four trimmed private MP4s in VIDEO_DIR.")
    args = parser.parse_args()
    with (ROOT / "data" / "test_manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        clips = {row["clip_id"]: row for row in csv.DictReader(file)}
    if args.extract is not None:
        extract_mirrors(args.extract, clips)
    else:
        compare(clips)

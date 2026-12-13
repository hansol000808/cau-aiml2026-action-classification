from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import mediapipe as mp
import numpy as np


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def extract_3d_keypoints(video_path, output_path, *, mirror=False):
    cap = cv2.VideoCapture(str(video_path))
    rows = []
    frame_idx = 0
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        with mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if mirror:
                    frame = cv2.flip(frame, 1)
                result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if result.pose_world_landmarks:
                    for index, point in enumerate(result.pose_world_landmarks.landmark):
                        rows.append((frame_idx, index, point.x, -point.y, point.z, point.visibility))
                frame_idx += 1
    finally:
        cap.release()

    if not rows:
        raise ValueError(f"No pose detected: {video_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output_path.parent, suffix=".npz", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        np.savez(temp_path, data=np.asarray(rows, dtype=np.float64))
        temp_path.replace(output_path)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"{video_path.name}: {len(rows) // 33}/{frame_idx} frames -> {output_path.name}")


def main():
    count = 0
    for split, destination in (("dev", "raw_keypoints"), ("test", "test_keypoints")):
        input_dir = DATA_DIR / "raw_videos" / split
        for video in sorted(input_dir.glob("*/*.mp4")):
            output = DATA_DIR / destination / video.parent.name / video.with_suffix(".npz").name
            extract_3d_keypoints(video, output)
            count += 1
    if not count:
        raise SystemExit("Place trimmed MP4 files in data/raw_videos/{dev,test}/<class>/ first.")


if __name__ == "__main__":
    main()

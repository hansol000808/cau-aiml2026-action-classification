import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
sys.path.insert(0, str(ROOT / "scripts"))

from motion_model import ActionMLP, LABELS, encode, knee_flexion, load_model, predict_windows
from p1_2_post_processing import create_height_corrected_target, load_raw_keypoints, smooth_motion
from p2_create_dataset import SEED, SEQ_LENGTH, STRIDE, create_sequences, split_video_paths
from p3_train_mlp import BATCH_SIZE, EPOCHS, LEARNING_RATE, run_epoch
from p4_predict import labelled_scores, write_csv
from evaluation import summarize, pose_tables


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def dev_split():
    rows = {r["clip_id"]: r for r in read_rows(ROOT / "data/dev_manifest.csv")}
    rng = np.random.default_rng(SEED)
    split = {"train": [], "val": []}
    for label in LABELS:
        ids = sorted(clip for clip, row in rows.items() if row["label"] == label)
        training, validation = split_video_paths(ids, rng)
        for name, group in (("train", training), ("val", validation)):
            for clip in group:
                if rows[clip]["split"] != name:
                    raise ValueError(f"Unexpected split for {clip}")
                split[name].append(rows[clip])
    return split


def prepare(rows, kind, transform=None):
    motions = {}
    for row in rows:
        clip = row["clip_id"]
        if kind == "test":
            path = ROOT / row["keypoints"]
        elif kind == "mirrored":
            path = HERE / "mirrored" / f"{clip}.npz"
        else:
            path = ROOT / "data/raw_keypoints" / row["label"] / f"{clip}.npz"
        frames, coordinates = load_raw_keypoints(path)
        np.testing.assert_array_equal(frames, np.arange(int(row["frames"])))
        if transform is not None:
            coordinates = transform(coordinates)
        motions[clip] = create_height_corrected_target(smooth_motion(frames, coordinates))
    return motions


def inputs(rows, motions):
    windows, targets = [], []
    for row in rows:
        group = create_sequences(motions[row["clip_id"]])
        windows.extend(group)
        targets.extend([LABELS.index(row["label"])] * len(group))
    return torch.from_numpy(encode(windows, "legs")), torch.tensor(targets, dtype=torch.int64)


def train(seed, use_flip, original, reflected, validation):
    torch.manual_seed(seed)
    X, y = original
    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(*validation), batch_size=BATCH_SIZE)
    model = ActionMLP("legs")
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 50]))
    best_accuracy = -1
    for epoch in range(1, EPOCHS + 1):
        if use_flip:
            mask = torch.from_numpy(rng.random(len(y)) < 0.5)
            dataset.tensors = (torch.where(mask[:, None, None], reflected, X), y)
        run_epoch(model, loader, optimizer)
        _, accuracy = run_epoch(model, val_loader)
        if accuracy > best_accuracy:
            best_accuracy, best_epoch = accuracy, epoch
            best_weights = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    model.load_state_dict(best_weights)
    return model.eval(), best_epoch


def predict(rows, motions, model, name, condition=None):
    videos, windows = [], []
    for row in rows:
        clip, label = row["clip_id"], row["label"]
        starts, scores = predict_windows(model, motions[clip])
        base = {"clip_id": clip, "group": row.get("group", "validation"), "label": label, "model": name}
        if condition is not None:
            base["condition"] = condition
        fps, offset = float(row["fps"]), float(row["source_start_s"])
        for start, p in zip(starts, scores):
            start = int(start)
            result = labelled_scores(p)
            windows.append({**base, "start_frame": start, "end_frame_exclusive": start + SEQ_LENGTH,
                            "source_start_s": offset + start / fps, "source_end_s": offset + (start + SEQ_LENGTH) / fps,
                            **result, "correct": int(result["prediction"] == label)})
        result = labelled_scores(scores.mean(axis=0, dtype=np.float64))
        hits = int((scores.argmax(axis=1) == LABELS.index(label)).sum())
        videos.append({**base, "windows": len(starts), "correct_windows": hits, **result,
                       "correct": int(result["prediction"] == label)})
    return videos, windows


def evaluate_holdout(development, earlier, models):
    rows = read_rows(ROOT / "data/holdout_manifest.csv")
    ids = [r["clip_id"] for r in development + earlier + rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Overlapping video IDs")
    if len(rows) != 6 or any(sum(r["label"] == k for r in rows) != 2 for k in LABELS):
        raise ValueError("Expected two new videos per class")
    motions = prepare(rows, "test")
    rates = {r["clip_id"]: float(r["fps"]) for r in rows}
    videos, windows = [], []
    for name, model in models.items():
        v, w = predict(rows, motions, model, name)
        for r in w:
            fps = rates[r["clip_id"]]
            r["window"] = 1 + r["start_frame"] // STRIDE
            r["clip_start_s"] = r["start_frame"] / fps
            r["clip_end_s"] = r["end_frame_exclusive"] / fps
        videos.extend(v)
        windows.extend(w)
    folder = RESULTS / "holdout"
    folder.mkdir(exist_ok=True)
    write_csv(folder / "videos.csv", videos)
    write_csv(folder / "windows.csv", windows)
    pose_tables(development, rows, folder)
    print("\nAdditional evaluation (6 videos)")
    display(videos)
    summarize(videos, windows, folder)


def display(rows):
    for row in rows:
        print(row["clip_id"], row.get("condition", "original"), row["model"], row["prediction"],
              f"{row['correct_windows']}/{row['windows']}")


def save_test_knees(manifest, predictions):
    records, oblique = [], []
    for clip in manifest:
        _, raw = load_raw_keypoints(ROOT / clip["keypoints"])
        left = knee_flexion(raw[None], 23, 25, 27)[0] * 180
        right = knee_flexion(raw[None], 24, 26, 28)[0] * 180
        for row in predictions:
            if row["model"] != "flip50" or row["clip_id"] != clip["clip_id"]:
                continue
            start, end = row["start_frame"], row["end_frame_exclusive"]
            degrees = ((left[start:end] + right[start:end]) / 2).mean(dtype=np.float64)
            result = {"start_frame": start, "source_start_s": row["source_start_s"],
                      "source_end_s": row["source_end_s"], "mean_knee_flexion_deg": float(degrees),
                      "prediction": row["prediction"], "correct": row["correct"]}
            records.append({"clip_id": clip["clip_id"], "label": clip["label"], **result})
            if clip["clip_id"] == "personal_squat_oblique":
                oblique.append(result)
    write_csv(RESULTS / "test_knee.csv", records)
    write_csv(RESULTS / "oblique_knee.csv", oblique)


def main():
    parser = argparse.ArgumentParser(description="Compare the three fixed models on separate video sets.")
    parser.add_argument("--train", action="store_true", help="Also repeat validation training for seeds 42, 43 and 44.")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    split = dev_split()
    val = split["val"]
    val_motions = {kind: prepare(val, kind) for kind in ("original", "mirrored")}
    models = {"control": load_model(ROOT / "checkpoints/final.pt"), "flip50": load_model(HERE / "flip50_seed42.pt")}

    torch.set_num_threads(2)
    videos, windows = [], []
    for name, model in models.items():
        for condition, motions in val_motions.items():
            v, w = predict(val, motions, model, name, condition)
            videos.extend(v)
            windows.extend(w)
    write_csv(RESULTS / "validation_videos.csv", videos)
    write_csv(RESULTS / "validation_windows.csv", windows)
    display(videos)

    if args.train:
        training = split["train"]
        original = inputs(training, prepare(training, "original"))
        reflected, reflected_y = inputs(training, prepare(training, "mirrored"))
        assert torch.equal(original[1], reflected_y)
        validation = inputs(val, val_motions["original"])
        outcomes = []
        for seed in (42, 43, 44):
            for name in models:
                model, epoch = train(seed, name == "flip50", original, reflected, validation)
                if seed == 42:
                    for key, weights in model.state_dict().items():
                        torch.testing.assert_close(weights, models[name].state_dict()[key])
                for condition, motions in val_motions.items():
                    v, _ = predict(val, motions, model, name, condition)
                    outcomes.extend(dict(seed=seed, epoch=epoch, **row) for row in v)
        write_csv(RESULTS / "validation_seeds.csv", outcomes)
        print("Validation training complete for seeds 42, 43 and 44.")

    torch.set_num_threads(1)
    test = read_rows(ROOT / "data/test_manifest.csv")
    test_motions = prepare(test, "test")
    videos, windows = [], []
    for row in test:
        for name, model in models.items():
            v, w = predict([row], test_motions, model, name)
            videos.extend(v)
            windows.extend(w)
    write_csv(RESULTS / "test_videos.csv", videos)
    write_csv(RESULTS / "test_windows.csv", windows)
    save_test_knees(test, windows)
    baseline = load_model(ROOT / "checkpoints/baseline.pt")
    base_videos, base_windows = predict(test, test_motions, baseline, "baseline")
    print("\nOriginal evaluation (7 videos)")
    display(base_videos + videos)
    summarize(base_videos + videos, base_windows + windows, RESULTS, "test_")
    development = read_rows(ROOT / "data/dev_manifest.csv")
    evaluate_holdout(development, test, {"baseline": baseline, **models})


if __name__ == "__main__":
    main()

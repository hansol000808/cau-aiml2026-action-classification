import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from motion_model import ActionMLP, LABELS, encode, load_model, predict_windows
from p2_create_dataset import INPUT_DIR, OUTPUT_DIR, SEED, SEQ_LENGTH, STRIDE, split_video_paths

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"
EPOCHS = 30
BATCH_SIZE = 16
LEARNING_RATE = 0.001


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def split_and_check():
    with (ROOT / "data" / "dev_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        records = {row["clip_id"]: row for row in csv.DictReader(stream)}
    rng = np.random.default_rng(SEED)
    ordered = {"train": [], "val": []}
    for label in LABELS:
        paths = sorted((INPUT_DIR / label).glob("*.npy"))
        training, validation = split_video_paths(paths, rng)
        for split, files in (("train", training), ("val", validation)):
            for path in files:
                row = records[path.stem]
                if row["split"] != split or row["label"] != label:
                    raise ValueError(f"Unexpected development split for {path.stem}")
                ordered[split].append(row)
    if set(records) != {r["clip_id"] for rows in ordered.values() for r in rows}:
        raise ValueError("Processed development files and the split manifest differ")
    return ordered


def data_loader(split, variant, records):
    X = np.load(OUTPUT_DIR / f"X_{split}.npy")
    y = np.load(OUTPUT_DIR / f"y_{split}.npy")
    # Reconstruct the per-video order and check the provenance of each cached window.
    sequences, targets = [], []
    for row in records:
        motion = np.load(INPUT_DIR / row["label"] / (row["clip_id"] + ".npy"))
        for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
            sequences.append(motion[start:start + SEQ_LENGTH].reshape(SEQ_LENGTH, 99))
            targets.append(LABELS.index(row["label"]))
    np.testing.assert_array_equal(X, np.asarray(sequences, dtype=np.float32))
    np.testing.assert_array_equal(y, np.asarray(targets, dtype=np.int64))
    data = TensorDataset(torch.from_numpy(encode(X, variant)), torch.from_numpy(y))
    return DataLoader(data, batch_size=BATCH_SIZE, shuffle=split == "train")


def run_epoch(model, batches, optimizer=None):
    training = optimizer is not None
    model.train(training)
    count = correct = 0
    total_loss = 0.
    with torch.set_grad_enabled(training):
        for X, y in batches:
            if training:
                optimizer.zero_grad()
            logits = model(X)
            loss = torch.nn.functional.cross_entropy(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count


def summarize(model, records):
    windows, videos = [], []
    for row in records:
        clip, label = row["clip_id"], row["label"]
        motion = np.load(INPUT_DIR / label / (clip + ".npy"))
        starts, probs = predict_windows(model, motion)
        fps = float(row["fps"])
        for start, p in zip(starts, probs):
            windows.append(dict(clip_id=clip, label=label, start_frame=int(start),
                                end_frame_exclusive=int(start) + SEQ_LENGTH,
                                start_s=start / fps, end_s=(start + SEQ_LENGTH) / fps,
                                prediction=LABELS[int(p.argmax())],
                                **{f"p_{name}": float(score) for name, score in zip(LABELS, p)}))
        means = probs.mean(axis=0, dtype=np.float64)
        videos.append(dict(clip_id=clip, label=label,
                           correct_windows=int((probs.argmax(axis=1) == LABELS.index(label)).sum()),
                           windows=len(starts), prediction=LABELS[int(means.argmax())],
                           **{f"mean_p_{name}": float(score) for name, score in zip(LABELS, means)}))
    return windows, videos


def train(variant, seed, temp_dir):
    torch.manual_seed(seed)
    split = split_and_check()
    train_data = data_loader("train", variant, split["train"])
    val_data = data_loader("val", variant, split["val"])
    model = ActionMLP(variant)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    folder = RESULTS / f"{variant}_seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if seed == 42 and variant in ("baseline", "legs"):
        path = CHECKPOINTS / ("baseline.pt" if variant == "baseline" else "final.pt")
    else:
        path = Path(temp_dir) / "validation.pt"
    best_acc = -1
    history = []
    for epoch in range(1, EPOCHS + 1):
        loss, acc = run_epoch(model, train_data, opt)
        val_loss, val_acc = run_epoch(model, val_data)
        history.append(dict(epoch=epoch, train_loss=loss, train_accuracy=acc,
                            val_loss=val_loss, val_accuracy=val_acc))
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            torch.save(dict(variant=variant, labels=list(LABELS), seed=seed, epoch=epoch,
                            weights=model.state_dict()), path)
    windows, videos = summarize(load_model(path), split["val"])
    out = dict(variant=variant, seed=seed, epoch=best_epoch,
               val_loss=history[best_epoch - 1]["val_loss"],
               correct_windows=sum(v["correct_windows"] for v in videos),
               n_windows=len(windows), correct_videos=sum(v["label"] == v["prediction"] for v in videos),
               n_videos=len(videos), videos=videos)
    for name, rows in (("history", history), ("windows", windows), ("videos", videos)):
        write_csv(folder / f"{name}.csv", rows)
    (folder / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{variant} seed {seed}, epoch {best_epoch}: {out['correct_windows']}/{len(windows)} windows, "
          f"{out['correct_videos']}/{len(videos)} videos")
    print([(v["label"], v["correct_windows"], v["windows"], v["prediction"]) for v in videos])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["baseline", "legs", "legs_knees"], default="legs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with TemporaryDirectory() as temp:
        train(args.variant, args.seed, temp)

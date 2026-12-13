import numpy as np
import torch

import compare as c


def unit(vector):
    length = np.linalg.norm(vector)
    if length < 1e-6:
        raise ValueError("Cannot define the body axes from this pose.")
    return vector / length


def align(coordinates):
    # 첫 5프레임에서 정한 축을 영상 전체에 적용
    ref = coordinates[:5].astype(np.float64).mean(axis=0)
    up = unit(ref[[11, 12]].mean(0) - ref[[23, 24]].mean(0))
    shoulders = ref[11] - ref[12]
    left = unit(shoulders - np.dot(shoulders, up) * up)
    axes = np.column_stack((left, up, np.cross(left, up)))
    return (coordinates @ axes).astype(np.float32)


def main():
    torch.set_num_threads(2)
    split = c.dev_split()
    train, val = split["train"], split["val"]
    original = c.inputs(train, c.prepare(train, "original", align))
    mirror, labels = c.inputs(train, c.prepare(train, "mirrored", align))
    assert torch.equal(original[1], labels)
    views = {view: c.prepare(val, view, align) for view in ("original", "mirrored")}
    validation = c.inputs(val, views["original"])

    results = []
    for seed in (42, 43, 44):
        for flip in (False, True):
            name = "aligned_flip50" if flip else "aligned"
            model, epoch = c.train(seed, flip, original, mirror, validation)
            for view, motions in views.items():
                videos, _ = c.predict(val, motions, model, name, view)
                results.extend(dict(seed=seed, epoch=epoch, **row) for row in videos)
                hits = sum(v["correct_windows"] for v in videos)
                total = sum(v["windows"] for v in videos)
                print(f"{seed} {name} {view}: {hits}/{total}")
    c.RESULTS.mkdir(parents=True, exist_ok=True)
    c.write_csv(c.RESULTS / "body_alignment.csv", results)


if __name__ == "__main__":
    main()

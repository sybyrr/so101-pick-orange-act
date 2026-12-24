"""Append the good parts of collected episodes to a copy of a LeRobot dataset. Runs in the training environment.

    python scripts/build_dataset.py --source data/cohab_orange --collected runs/align runs/regrasp --out data/my_corrections

A takeover becomes one episode when it reached its goal:
  align                  the policy lifted the orange afterwards
  pick, place, recovery  the script did not give up, the orange was lifted and stayed in the plate for 60 steps, the
                         plate was not displaced and no other orange left it
The policy's own steps before and after it are added as well (task 4), without the 125 steps before a takeover, in which
the mistake happened. Every kind has its own task text, so that training can set its share (configs/main.yaml).
Normalization stays that of the source dataset.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

REPO_ID = "edge-inference/cohab-so101-pick-orange-dataset"
TASKS = {
    "pick": "Pick the orange that was left off the plate and put it into the plate.",
    "place": "Put the carried orange down well inside the plate and let go.",
    "align": "Move to the centre of the orange before closing, then put it into the plate.",
    "policy": "Pick three oranges and put them into the plate (the policy's own steps around a corrective takeover).",
    "recovery": "Take over where the arm has stalled or folded with an orange left: pick that orange and put it into the plate.",
}
PLATE_BOX, RELEASE_M, HOLD_STEPS = np.array([0.10, 0.10, 0.07]), 0.10, 60
BEFORE_TAKEOVER, SHORTEST = 125, 50


def in_plate(rows: dict) -> np.ndarray:
    """(steps, oranges)"""
    return (np.abs(rows["oranges"] - rows["plate"][:, None]) < PLATE_BOX).all(2)


def stayed_in_plate(rows: dict, steps: np.ndarray, k: int, success: bool) -> bool:
    """steps: those of the takeover, k: its orange"""
    first, end = steps[0], min(steps[-1] + 1, len(rows["who"]) - 1)
    inside = in_plate(rows)
    away = np.linalg.norm(rows["hand"] - rows["oranges"][:, k, None], axis=2).min(1) > RELEASE_M
    resting = inside[:, k] & away
    before, after = np.argmin(np.r_[resting[:end][::-1], False]), np.argmin(np.r_[resting[end:], False])
    to_the_end = success and end + after == len(resting)  # the episode was a success and ended early
    enough = after > 0 and before + after >= (20 if to_the_end else HOLD_STEPS)
    lifted = rows["oranges"][first:end, k, 2].max() > rows["oranges"][first, k, 2] + 0.03
    later = min(end + HOLD_STEPS, len(resting) - 1)
    plate_moved = np.linalg.norm(rows["plate"][later] - rows["plate"][first]) > 0.02
    knocked_off = (inside[first] & ~inside[later] & (np.arange(inside.shape[1]) != k)).any()
    return bool(enough and lifted and not plate_moved and not knocked_off)


def segments(folder: Path):
    """(task, steps, rows) of everything in an episode that is worth learning"""
    record = json.loads((folder / "episode.json").read_text(encoding="utf-8"))
    rows = dict(np.load(folder / "rows.npz"))
    own = rows["who"] == -1
    for i, t in enumerate(record["takeovers"]):
        steps = np.flatnonzero(rows["who"] == i)
        if not len(steps):
            continue
        own[max(0, steps[0] - BEFORE_TAKEOVER):steps[0]] = False
        if t["gave_up"] and not (t["gave_up"] == "episode ended" and record["success"]):
            continue
        if t["kind"] == "align" or stayed_in_plate(rows, steps, t["orange"], record["success"]):
            yield TASKS[t["kind"]], steps, rows
    for run in np.split(np.arange(len(own)), np.flatnonzero(np.diff(own)) + 1):
        if own[run[0]] and len(run) >= SHORTEST:
            yield TASKS["policy"], run, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--collected", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from PIL import Image

    shutil.copytree(a.source, a.out)
    dataset = LeRobotDataset.resume(REPO_ID, root=a.out, video_backend="pyav")
    found = [(task, steps, rows, folder) for run in a.collected for folder in sorted(run.glob("ep*")) for task, steps, rows in segments(folder)]
    order = list(TASKS.values())
    for task, steps, rows, folder in sorted(found, key=lambda s: order.index(s[0])):  # stable: episodes stay in order
        for t in steps:
            dataset.add_frame({f"observation.images.{c}": np.asarray(Image.open(folder / f"{t:04d}_{c}.jpg")) for c in ("front", "wrist")}
                              | {"observation.state": rows["joints"][t].astype(np.float32),
                                 "action": rows["command"][t].astype(np.float32), "task": task})
        dataset.save_episode(parallel_encoding=False)
    dataset.finalize()
    shutil.copyfile(a.source / "meta" / "stats.json", a.out / "meta" / "stats.json")
    for task in order:
        n = [len(s[1]) for s in found if s[0] == task]
        print(f"{len(n):4d} segments, {sum(n):6d} frames: {task}")


if __name__ == "__main__":
    main()

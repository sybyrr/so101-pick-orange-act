"""Collect the human grasps of the 90 training demonstrations for the recovery expert.

    python scripts/build_human_grasps.py --demos data/cohab_orange --out data/human_grasps.json

A grasp is a gripper command that falls from open to closed with the hand at the table, followed by a lift of 3 cm before
the gripper opens again. Kept are the commands and joints from its first row to that lift.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pick_orange.kinematics import Kinematics  # noqa: E402
from pick_orange.teacher import CLOSED, OPEN  # noqa: E402

TABLE_Z, LIFT_M = 0.985, 0.03            # m
CLEAR_M, ROWS_MIN, ROWS_MAX = 0.08, 25, 150  # "near" starts this far from the close point, within these rows before it


def closes(grip: np.ndarray):
    armed = False
    for t in range(1, len(grip)):
        if grip[t] >= OPEN:
            armed = True
        elif armed and grip[t] <= CLOSED:
            armed = False
            yield t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demos", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    kinematics = Kinematics()
    axis = (kinematics.root @ kinematics.chain[0][0])[:2, 3]
    bearing = lambda p: float(np.arctan2(p[1] - axis[1], p[0] - axis[0]))  # noqa: E731
    b0, b1 = (bearing(p) for p in kinematics.grasp_point([[0, -20, 20, 60, 0], [1, -20, 20, 60, 0]]))
    library = dict(pan_axis=axis.tolist(), radians_per_pan=b1 - b0, near=[], start=[])

    table = pd.read_parquet(a.demos / "data", columns=["episode_index", "frame_index", "observation.state", "action"])
    for episode, rows in table.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
        if episode >= 90:  # held out
            break
        joints, commands = np.stack(rows["observation.state"]).astype(float), np.stack(rows["action"]).astype(float)
        hand, grip = kinematics.grasp_point(joints), commands[:, 5]
        for n, t in enumerate(closes(grip)):
            if t < 2 * ROWS_MIN or hand[t, 2] >= TABLE_Z:
                continue
            opened = np.flatnonzero(grip[t:] >= OPEN)
            end = t + opened[0] if len(opened) else len(grip)
            lifted = np.flatnonzero(hand[t:end, 2] >= hand[t, 2] + LIFT_M)
            if not len(lifted):
                continue

            def entry(first: int) -> dict:
                part = slice(first, t + lifted[0] + 1)
                return dict(episode=int(episode), row=int(t), close_row=int(t - first), commands=commands[part].round(4).tolist(),
                            joints=joints[part].round(4).tolist(), first=hand[first].round(5).tolist(), close=hand[t].round(5).tolist(),
                            reach=float(np.linalg.norm(hand[t, :2] - axis)), bearing=bearing(hand[t]))

            begin = max(t - ROWS_MAX, 0)
            far = np.flatnonzero(np.linalg.norm(hand[begin:t - ROWS_MIN + 1] - hand[t], axis=1) >= CLEAR_M)
            if len(far) and grip[begin + far[-1]:t].min() > CLOSED:
                library["near"].append(entry(begin + far[-1]))
            folded = np.flatnonzero((joints[:t, 1] < -85) & (joints[:t, 2] > 85))
            if n == 0 and len(folded):
                library["start"].append(entry(folded[-1]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(library), encoding="utf-8")
    print(f"{len(library['near'])} grasps, {len(library['start'])} from the folded arm")


if __name__ == "__main__":
    main()

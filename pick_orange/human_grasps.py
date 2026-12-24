"""Human grasps from the demonstrations, turned about the pan axis so that they fit an orange somewhere else.

The recovery demonstrations replay the last part of a human grasp instead of a scripted one, so the final approach, the
opening of the gripper and the moment it closes are a person's. scripts/build_human_grasps.py writes the library.

  near   from the last row at which the hand was still 8 cm from the point where it closed
  start  the first grasp of an episode, from the folded arm on
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MAX_REACH_ERROR, MAX_HEIGHT_ERROR = 0.01, 0.01  # m, between the orange and the point where the human closed the gripper
MAX_USES = 6


class HumanGrasps:
    def __init__(self, path: Path) -> None:
        library = json.loads(path.read_text(encoding="utf-8"))
        self.axis, self.radians_per_pan = np.array(library["pan_axis"]), library["radians_per_pan"]
        self.grasps = {kind: library[kind] for kind in ("near", "start")}
        self.uses, self.lifts = {}, {}  # (episode, row) -> how often it was replayed, and lifted minus missed

    def note(self, grasp: dict, lifted: bool) -> None:
        self.lifts[grasp["id"]] = self.lifts.get(grasp["id"], 0) + (1 if lifted else -1)

    def fitting(self, orange: np.ndarray, kind: str) -> dict | None:
        """the grasp that closes nearest to this orange (x, y, z) after a turn about the pan axis, or None. Grasps that
        have mostly missed or have been used MAX_USES times come last."""
        offset = orange[:2] - self.axis
        reach, bearing, best = np.linalg.norm(offset), np.arctan2(offset[1], offset[0]), None
        for g in self.grasps[kind]:
            commands, joints = np.array(g["commands"]), np.array(g["joints"])
            turn = (bearing - g["bearing"] + np.pi) % (2 * np.pi) - np.pi
            pan = turn / self.radians_per_pan
            pans = np.r_[commands[:, 0], joints[:, 0]] + pan
            error = abs(g["reach"] - reach)
            if pans.min() < -100 or pans.max() > 100 or abs(g["close"][2] - orange[2]) > MAX_HEIGHT_ERROR or error > MAX_REACH_ERROR:
                continue
            key = (g["episode"], g["row"])
            rank = (self.uses.get(key, 0) >= MAX_USES or self.lifts.get(key, 0) < 0, error)
            if best is None or rank < best[0]:
                best = rank, g, commands, joints, turn, pan, key
        if best is None:
            return None
        _, g, commands, joints, turn, pan, key = best
        commands[:, 0] += pan
        joints[:, 0] += pan
        c, s = np.cos(turn), np.sin(turn)
        first = np.r_[self.axis + np.array([[c, -s], [s, c]]) @ (np.array(g["first"][:2]) - self.axis), g["first"][2]]
        return dict(id=key, commands=commands, joints=joints, first=first, close_row=g["close_row"])

    def use(self, grasp: dict) -> None:
        self.uses[grasp["id"]] = self.uses.get(grasp["id"], 0) + 1

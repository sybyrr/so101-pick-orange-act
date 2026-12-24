"""Forward kinematics of the SO-101 arm.

Joints are in lerobot units unless a name says radians: [pan, lift, elbow, wrist_flex, wrist_roll] in -100..100, gripper
in 0..100.
The grasp point is where the centre of a held orange sits between the jaws, in world coordinates (m).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name("data")


class Kinematics:
    def __init__(self) -> None:
        fk = json.loads((DATA / "so101_fk.json").read_text(encoding="utf-8"))
        self.limits_deg, self.limits_units = np.array(fk["usd_limits_deg"])[:5], np.array(fk["motor_limits"])[:5]
        self.root, self.grasp_offset = np.array(fk["root"]), np.array(fk["c_local"])
        self.chain = [(np.array(link["X0"]), link["axis"], link["sign"], np.array(link["X1_inv"])) for link in fk["chain"]]

    def radians(self, units: np.ndarray) -> np.ndarray:
        lo, hi = self.limits_units.T
        lo_deg, hi_deg = self.limits_deg.T
        return np.radians((units - lo) / (hi - lo) * (hi_deg - lo_deg) + lo_deg)

    def grasp_point(self, joints: np.ndarray) -> np.ndarray:
        """(n, 5 or 6) joint rows, or a single one -> (n, 3)"""
        rows = np.atleast_2d(np.asarray(joints, dtype=float))[:, :5]
        return np.array([self.grasp_point_radians(row) for row in self.radians(rows)])

    def grasp_point_radians(self, angles: np.ndarray) -> np.ndarray:
        """the 5 arm angles in radians -> (3,)"""
        T = self.root
        for angle, (X0, axis, sign, X1_inv) in zip(angles, self.chain):
            c, s = np.cos(sign * angle), np.sin(sign * angle)
            i, j = {"X": (1, 2), "Y": (2, 0), "Z": (0, 1)}[axis]
            R = np.eye(4)
            R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
            T = T @ X0 @ R @ X1_inv
        return T[:3, 3] + T[:3, :3] @ self.grasp_offset


def folded(joints: np.ndarray) -> bool:
    """the arm is folded back, as at the start of an episode"""
    return bool(joints[1] < -85 and joints[2] > 85)

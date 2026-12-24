"""Move the hand over the orange just before the policy closes the gripper.

When a new answer of the policy is about to close the gripper, the place where the hand will be at that moment is
predicted. If it misses the nearest orange by 2.5 to 6 cm, the policy's arm commands are shifted sideways so that the
gripper closes at the centre of the orange. Height, wrists and gripper stay the policy's, and it lifts the orange itself.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from pick_orange.teacher import CLOSED, HORIZON, OPEN

MISS_MIN, MISS_MAX = 0.025, 0.06  # m
LAG = np.array([0.3042, 0.2738, 0.27, 0.1193, 0.3663])  # share of the way to its command each joint goes per step (fitted)
REACH_BIAS = 0.005                # the hand ends this much farther out than the lag alone predicts (fitted)
RAMP_M, RAMP_MIN, SETTLE = 0.004, 6, 5  # the shift grows by 4 mm per step and is complete 5 steps before the close
CHASE_M = 0.01                    # an orange that is being pushed is followed by at most this much
HOLD_STEPS, RELEASE_STEPS = 120, 15
LAST_STEP = 1650


def smooth(x: float) -> float:
    x = min(1.0, x)
    return x * x * (3.0 - 2.0 * x)


class AlignExpert:
    corrects_policy, kind = True, "align"

    def __init__(self, sim, arm) -> None:
        self.sim, self.arm = sim, arm

    def reset(self) -> None:
        self.table = self.arm.oranges()[:, 2].cpu().numpy()
        self.armed, self.orange = False, None  # armed: the gripper command has been open since the last close

    def watch(self, policy, step: int):
        return self._correct(policy) if policy.row == 1 and self._will_miss(policy, step) else None

    def _will_miss(self, policy, step: int) -> bool:
        close = None
        grip = policy.chunk[:HORIZON, 5]
        for i, g in enumerate(grip):
            if g >= OPEN:
                self.armed = True
            elif self.armed and g <= CLOSED:
                self.armed, close = False, i if close is None else close
        if close is None or step > LAST_STEP or (grip[close + 1:close + 5] >= OPEN).any():
            return False
        self.close = close
        self.commands = policy.actions[:, :5].cpu().numpy().astype(float)
        angles = self.arm.angles().cpu().numpy().astype(float)
        for command in self.commands[:close + 1]:
            angles = angles + LAG * (command - angles)
        predicted = self.arm.kinematics.grasp_point_radians(angles)

        centres = self.arm.oranges().cpu().numpy().astype(float)
        distance = np.linalg.norm(centres - predicted, axis=1)
        k = int(distance.argmin())
        second = np.sort(distance)[1]
        if self.sim.in_plate()[k] or centres[k, 2] > self.table[k] + 0.02 or distance[k] > 0.10 or second - distance[k] < 0.01:
            return False
        outward = centres[k, :2] - self.arm.base[:2].cpu().numpy()
        self.predicted = predicted[:2] + REACH_BIAS * outward / np.linalg.norm(outward)
        self.orange, self.miss = k, centres[k, :2] - self.predicted
        size = float(np.linalg.norm(self.miss))
        self.ramp = max(RAMP_MIN, math.ceil(size / RAMP_M))
        if not MISS_MIN <= size <= MISS_MAX or self.ramp + SETTLE > close:
            return False
        return all(self._shifted(c, smooth((i + 1) / self.ramp) * self.miss) is not None for i, c in enumerate(self.commands))

    def _shifted(self, command: np.ndarray, shift: np.ndarray) -> np.ndarray | None:
        """arm angles that move the grasp point of `command` sideways at the same height (both wrist angles are kept)"""
        point = self.arm.kinematics.grasp_point_radians
        limits = self.arm.robot.data.soft_joint_pos_limits[0, self.arm.arm_ids[:3]].cpu().numpy()
        lo, hi = np.minimum(limits[:, 0], command[:3]), np.maximum(limits[:, 1], command[:3])
        goal, q = point(command) + np.r_[shift, 0.0], command.copy()
        for _ in range(20):
            error = goal - point(q)
            if np.abs(error).max() < 1e-6:
                break
            J = np.array([(point(q + 1e-5 * np.eye(5)[j]) - point(q)) / 1e-5 for j in range(3)]).T
            turn = np.linalg.solve(J.T @ J + 1e-8 * np.eye(3), J.T @ error)
            q[:3] += turn * min(1.0, 0.15 / np.abs(turn).max())
        q[:3] = np.clip(q[:3], lo, hi)
        return q if np.linalg.norm(goal - point(q)) <= 5e-4 else None

    def _correct(self, policy):
        shift, last, shares = np.zeros(2), None, []
        limit = float(np.linalg.norm(self.miss)) + CHASE_M
        height, raised, step = None, 0, 0

        def command():
            """the policy's command of this step with the shift added; where the arm cannot reach, as much of it as fits"""
            nonlocal last
            own = policy.action[0, :5].cpu().numpy().astype(float)
            q = next((q for share in (1.0, 0.75, 0.5, 0.25) if (q := self._shifted(own, share * shift)) is not None), own)
            out = policy.action.clone()
            out[0, :5] = self.arm.tensor(q)
            return out

        while step <= self.close + HOLD_STEPS:
            centre = self.arm.oranges()[self.orange]
            if step <= self.close:  # follow the orange until the gripper closes, then keep the shift
                goal = centre[:2].cpu().numpy() - self.predicted
                goal = goal * min(1.0, limit / np.linalg.norm(goal))
                change = smooth((step + 1) / self.ramp) * goal - shift
                shift = shift + change * min(1.0, 0.006 / max(np.linalg.norm(change), 1e-9))
            else:
                height = float(centre[2]) if height is None else height
                near = float(torch.linalg.norm(centre - self.arm.grasp_point())) < 0.05
                raised = raised + 1 if near and float(centre[2]) >= height + 0.03 else 0
                if raised >= 6 or float(self.sim.to_units(policy.action)[0, 5]) >= OPEN:
                    break
            yield command()
            step += 1
        full = shift
        for i in range(1, RELEASE_STEPS):
            shift = full * (1.0 - i / RELEASE_STEPS)
            yield command()
        return None if raised >= 6 else "not lifted"

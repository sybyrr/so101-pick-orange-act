"""Pick up an orange that was missed and pushed away, and put a carried orange down well inside the plate.

pick   an orange has been lying still for 75 steps more than 5 cm from where it started, outside the plate, and the
       gripper is open and at least 8 cm away. The arm goes up, across and down to it, closes, and carries it to the plate.
place  an orange is being carried over the rim of the plate, and the gripper starts to open or the hand moves outwards.
       The arm carries it inside and lets go there.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch

SPEED = 0.002                       # m per step
REST_STEPS, MOVED_M, AWAY_M = 75, 0.05, 0.08
RIM = 0.09, 0.13                    # largest of |x| and |y| from the plate centre: a carried orange over the rim
CARRIED_M, LOST_M = 0.05, 0.06      # orange to grasp point while it is held / when it has been dropped
CLOSE_AT, CLOSE_AT_LATEST = 0.012, 0.014
APPROACH_MAX, REACH_MAX, CARRY_MAX = 420, 60, 500
CLOSE_STEPS, OPEN_STEPS, RETREAT_MAX = 30, 25, 150
PAUSE = 25                          # steps after a takeover before the next one


class RegraspExpert:
    corrects_policy = False

    def __init__(self, sim, arm) -> None:
        self.sim, self.arm = sim, arm
        self.grip_open = float(np.median([g["grip"] for g in arm.usual_grasps]))
        self.open_limit = float(sim.to_radians(np.array([[0, 0, 0, 0, 0, 38.0]]))[0, 5])

    def reset(self) -> None:
        self.start = self.arm.oranges().clone()
        self.table = self.start[:, 2]
        self.history = deque(maxlen=REST_STEPS)
        self.grips = deque(maxlen=6)   # the policy's last gripper commands
        self.given_up = {}             # orange -> where it lay when the arm could not get to it
        self.pause, self.orange, self.kind = 0, None, None
        self._forget_carry()

    def _forget_carry(self) -> None:
        n = len(self.start)
        self.carried, self.was_inside, self.outward = [0] * n, [False] * n, [deque(maxlen=7) for _ in range(n)]

    def watch(self, policy, step: int):
        oranges = self.arm.oranges()
        self.history.append(oranges.clone())
        rim = self._about_to_drop_at_rim(oranges, float(self.sim.to_units(policy.action)[0, 5]))
        self.pause = max(0, self.pause - 1)
        if self.pause or not REST_STEPS <= step <= 1500:
            return None
        if rim is not None:
            self.orange, self.kind = rim, "place"
            return self._run(self._place())
        if policy.row == 1 and step <= 1300 and (k := self._left_behind(oranges)) is not None:
            self.orange, self.kind = k, "pick"
            return self._run(self._pick())
        return None

    # ---- when to step in ----
    def _about_to_drop_at_rim(self, oranges, next_grip: float) -> int | None:
        opening = next_grip >= 20.0 and len(self.grips) == 6 and next_grip - self.grips[0] >= 4.0
        self.grips.append(next_grip)
        hand, found = self.arm.grasp_point(), None
        for k, centre in enumerate(oranges):
            offset = centre[:2] - self.arm.plate()[:2]
            side = float(offset.abs().max())
            held = float(torch.linalg.norm(centre - hand)) < CARRIED_M and float(centre[2] - self.table[k]) > 0.03
            self.carried[k] = self.carried[k] + 1 if held else 0
            self.was_inside[k] = self.carried[k] >= 4 and (self.was_inside[k] or side < 0.08)
            d = self.outward[k]
            d.append(float(torch.linalg.norm(offset)))
            leaving = len(d) == 7 and all(b > a for a, b in zip(d, list(d)[1:])) and d[-1] - d[0] >= 0.01
            if self.carried[k] >= 4 and RIM[0] <= side <= RIM[1] and (opening or (self.was_inside[k] and leaving)):
                found = k
        return found

    def _left_behind(self, oranges) -> int | None:
        inside, hand = self.sim.in_plate(), self.arm.grasp_point()
        if any(float(c[2] - z) > 0.015 and not there for c, z, there in zip(oranges, self.table, inside)):
            return None  # one is being carried
        if float(self.arm.robot.data.joint_pos[0, self.arm.grip_id]) < self.open_limit or len(self.history) < REST_STEPS:
            return None
        past, best = torch.stack(list(self.history)), None
        for k, centre in enumerate(oranges):
            reach = float(torch.linalg.norm(centre[:2] - self.arm.base[:2]))
            if (inside[k] or float(torch.linalg.norm(centre[:2] - self.start[k, :2])) <= MOVED_M
                    or float(torch.linalg.norm(past[:, k] - centre, dim=1).max()) > 0.0155
                    or not self.arm.reach[0] <= reach <= self.arm.reach[1]
                    or (k in self.given_up and float(torch.linalg.norm(centre[:2] - self.given_up[k])) < 0.02)):
                continue
            distance = float(torch.linalg.norm(centre[:2] - hand[:2]))
            if distance > AWAY_M and (best is None or distance < best[0]):
                best = distance, k
        return None if best is None else best[1]

    # ---- what to do ----
    def _run(self, script):
        """after a script that gave up, let go of whatever is held"""
        why = yield from script
        if why:
            self.arm.go([self.arm.grasp_point().clone()], grip=self.grip_open)
            for _ in range(10):
                yield self.arm.follow(SPEED)
        self.pause = PAUSE
        self._forget_carry()
        return why

    def _pick(self):
        arm, k = self.arm, self.orange
        centre = arm.oranges()[k].clone()
        goal, usual = arm.above_orange(centre)
        arm.take_over()
        table = float(self.table[k])
        arm.go([arm.raised(arm.grasp_point(), table), arm.raised(goal, table), goal], arm.tensor(usual["joints"][3:5]), usual["grip"])
        there = 0
        for _ in range(APPROACH_MAX):
            yield arm.follow(SPEED)
            there = there + 1 if arm.on_last() and arm.distance() < 0.01 else 0
            if there == 10:
                break
        if arm.distance() > 0.015 or float(torch.linalg.norm(arm.oranges()[k] - centre)) > 0.01:
            self.given_up[k] = arm.oranges()[k, :2].clone()
            return "could not reach the orange"

        for _ in range(REACH_MAX):  # on to the centre of the orange, wherever it is now
            arm.go([arm.oranges()[k].clone()], arm.wrist, arm.grip_goal)
            if arm.distance() < CLOSE_AT:
                break
            yield arm.follow(SPEED)
        if arm.distance() >= CLOSE_AT_LATEST:
            self.given_up[k] = arm.oranges()[k, :2].clone()
            return "missed the orange"
        arm.grip = arm.grip_goal = arm.grip_hold
        for _ in range(CLOSE_STEPS):
            yield arm.follow(SPEED)
        return (yield from self._place(holding=True))

    def _place(self, holding: bool = False):
        arm, k = self.arm, self.orange
        if not holding:
            arm.take_over()
        goal, wrist = arm.on_plate(k)
        table = float(self.table[k])
        arm.go([arm.raised(arm.grasp_point(), table), arm.raised(goal, table), goal], wrist, arm.grip_hold)
        lost = there = 0
        for _ in range(CARRY_MAX):
            yield arm.follow(SPEED)
            centre = arm.oranges()[k]
            lost = lost + 1 if float(torch.linalg.norm(centre - arm.grasp_point())) > LOST_M else 0
            if lost == 10:
                return "dropped the orange"
            there = there + 1 if arm.on_last() and arm.distance() < 0.01 else 0
            touching = arm.on_last() and arm.distance() < 0.03 and arm.stuck()  # the orange may touch the plate earlier
            over_plate = float((centre[:2] - arm.plate()[:2]).abs().max()) < 0.10
            if over_plate and (there >= 5 or touching):
                break
        else:
            return "took too long"
        arm.grip = arm.grip_goal = self.grip_open
        for _ in range(OPEN_STEPS):
            yield arm.follow(SPEED)
        arm.go([arm.raised(goal, table)], arm.wrist)
        for _ in range(RETREAT_MAX):
            yield arm.follow(SPEED)
            if arm.distance() < 0.02:
                break
        return None

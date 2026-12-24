"""The Teacher: a main policy, a recovery policy that takes over when the arm has stalled, and rules for letting go.

`Teacher` answers like a single policy. It uses only what a policy gets: the images and joints sent with each query, and
the commands it has returned so far.

  main -> recovery   `Stall` fires. The recovery policy already answers this query.
  recovery -> main   the recovery policy closed the gripper, moved at least CARRY_M and opened it again.
  letting go         an orange has been held in one place for 17 queries (`HeldStill`): the gripper opens.
  free spot          an orange about to be put down on another one goes to a free spot of the plate (placing.py).
"""

from __future__ import annotations

import logging

import numpy as np

from pick_orange.kinematics import Kinematics, folded

HORIZON = 25                          # rows executed per query (1 row = 1/60 s)
OPEN, CLOSED = 38.0, 20.0             # gripper commands
HOLD = 8.0                            # the jaw stays this far above its command: something is between the jaws
STILL_M = 0.05                        # "in one place": all grasp points within this distance
CARRY_M = 0.08                        # 97 % of the closes that ended in the plate moved this far, 11 % of the empty ones
RELEASE_TO, RELEASE_STEP = 55.7, 5.3  # opening width and units per row, medians of the human demonstrations


class Stall:
    """Has the arm stalled? Asked once per query, answers with the name of the rule that fired, or None.

    open    gripper open in one place for 17 queries, and no close command for 400 rows
    folded  arm folded for 4 queries in a row, after it has been out at least once
    idle    in one place for 11 queries and nothing held for 20, whatever the gripper does
    """

    def __init__(self, kinematics: Kinematics, last_row: int = 1500) -> None:
        self.kinematics, self.last_row = kinematics, last_row
        self.reset()

    def reset(self, first_row: int = 0) -> None:
        """first_row: row of the episode at which this history starts"""
        self.first_row = first_row
        self.joints, self.points, self.gaps, self.grip = [], [], [], []  # per query, the last one per row
        self.armed, self.last_close, self.last_held, self.been_out = False, -10**6, 0, False

    def update(self, joints: np.ndarray, grip_commands: np.ndarray | None) -> str | None:
        """grip_commands: gripper commands executed since the previous query, None at the first query of a history"""
        i = len(self.joints)
        self.joints.append(joints)
        self.points.append(self.kinematics.grasp_point(joints)[0])
        for g in () if grip_commands is None else grip_commands:
            self.grip.append(float(g))
            if len(self.grip) == 1:
                continue
            if g >= OPEN:
                self.armed = True
            elif self.armed and g <= CLOSED:
                self.last_close, self.armed = len(self.grip) - 1, False
        self.gaps.append(float(joints[5] - self.grip[-1]) if self.grip else 0.0)
        if i and min(self.gaps[-2:]) > HOLD:
            self.last_held = i
        self.been_out = self.been_out or not folded(joints)

        row = HORIZON * i - 1  # last executed row of this history
        if i == 0 or self.first_row + row >= self.last_row:
            return None
        if folded(joints):
            return "folded" if self.been_out and i >= 3 and all(folded(j) for j in self.joints[-4:]) else None
        if (i >= 17 and self.last_close <= row - 400 and min(j[5] for j in self.joints[-3:]) >= OPEN
                and min(self.grip[-2 * HORIZON:]) >= OPEN and self._still(17)):
            return "open"
        if i - self.last_held >= 20 and np.median(self.gaps[-3:]) <= HOLD and self._still(11):
            return "idle"
        return None

    def _still(self, queries: int) -> bool:
        p = np.array(self.points[-queries:])
        return bool(np.linalg.norm(p - p[-1], axis=1).max() <= STILL_M)


class HeldStill:
    """Fires when something has been held in one place for 17 queries, then starts over."""

    def __init__(self, kinematics: Kinematics, last_row: int = 1700) -> None:
        self.kinematics, self.last_row = kinematics, last_row
        self.reset()

    def reset(self) -> None:
        self.queries, self.points, self.gaps = 0, [], []

    def update(self, joints: np.ndarray, last_grip: float | None) -> bool:
        """last_grip: the last gripper command before this query, None at the first"""
        self.points.append(self.kinematics.grasp_point(joints)[0])
        self.gaps.append(0.0 if last_grip is None else float(joints[5] - last_grip))
        row, self.queries = HORIZON * self.queries - 1, self.queries + 1
        p = np.array(self.points[-17:])
        fire = bool(len(self.points) > 17 and row < self.last_row and not folded(joints)
                    and np.linalg.norm(p - p[-1], axis=1).max() <= STILL_M and np.median(self.gaps[-3:]) > HOLD)
        if fire:
            self.points, self.gaps = [], []
        return fire


class Switch:
    """Decides which of the two policies answers the next query."""

    def __init__(self, kinematics: Kinematics) -> None:
        self.kinematics, self.stall = kinematics, Stall(kinematics)
        self.reset()

    def reset(self) -> None:
        self.stall.reset()
        self.query, self.recovering, self.new_history = 0, False, True

    def step(self, joints: np.ndarray, executed: np.ndarray | None) -> str | None:
        """executed: (25, 6) commands since the previous query, None at the first. Returns what changed, or None."""
        change = None
        if self.recovering:
            self._follow(executed)
            if self.put_down is not None and self.query > self.put_down:  # one more query, so that the hand is clear
                self.recovering, self.new_history, change = False, True, "main policy"
                self.stall.reset(first_row=HORIZON * self.query)
        if not self.recovering:
            why = self.stall.update(joints, None if self.new_history else executed[:, 5])
            self.new_history = False
            if why:
                self.recovering, change = True, f"recovery policy ({why})"
                self.armed, self.closed_at, self.put_down = bool(executed[-1, 5] >= OPEN), None, None
        self.query += 1
        return change

    def _follow(self, commands: np.ndarray) -> None:
        """watch the recovery policy's commands for: close, move at least CARRY_M, open"""
        for row in commands:
            if self.closed_at is None:
                if row[5] >= OPEN:
                    self.armed = True
                elif self.armed and row[5] <= CLOSED:
                    self.closed_at, self.armed = self.kinematics.grasp_point(row)[0], False
            elif row[5] >= OPEN:
                moved = np.linalg.norm((self.kinematics.grasp_point(row)[0] - self.closed_at)[:2])
                self.closed_at, self.armed = None, True
                if moved >= CARRY_M and self.put_down is None:
                    self.put_down = self.query


class Teacher:
    def __init__(self, main, recovery, free_spot: bool = True) -> None:
        """main, recovery: objects with info, image_keys, reset() and infer(joints, images) -> (chunk, 6)"""
        if main.info["chunk_size"] != recovery.info["chunk_size"] or main.image_keys != recovery.image_keys:
            raise ValueError("the two policies differ in chunk size or cameras")
        kinematics = Kinematics()
        self.main, self.recovery = main, recovery
        self.switch, self.held_still, self.placing = Switch(kinematics), HeldStill(kinematics), None
        if free_spot:
            from pick_orange.placing import FreeSpot

            self.placing = FreeSpot(kinematics)
        self.info, self.image_keys = main.info | {"recovery": recovery.info["checkpoint"], "free_spot": free_spot}, main.image_keys
        self.executed = None

    def reset(self) -> None:
        for part in (self.main, self.recovery, self.switch, self.held_still, self.placing):
            if part is not None:
                part.reset()
        self.executed = None

    def infer(self, joints: np.ndarray, images: dict[str, np.ndarray]) -> np.ndarray:
        state = np.asarray(joints, dtype=np.float64).reshape(-1)
        last = None if self.executed is None else self.executed[-1]
        change = self.switch.step(state, self.executed)
        if change:
            logging.info("query %d: %s", self.switch.query - 1, change)
        chunk = (self.recovery if self.switch.recovering else self.main).infer(joints, images)

        if self.held_still.update(state, None if last is None else float(last[5])):
            logging.info("query %d: held in one place, letting go", self.switch.query - 1)
            chunk = np.array(chunk)
            chunk[:, 5] = np.minimum(last[5] + RELEASE_STEP * np.arange(1, len(chunk) + 1), RELEASE_TO)
        if self.placing is not None:
            self.placing.look(state, images["front"])
            sent, record = self.placing.act(chunk, state, last)
            chunk = np.asarray(sent, dtype=chunk.dtype)
            if record is not None:
                logging.info("query %d: placing %s", self.switch.query - 1, record)
        self.executed = np.asarray(chunk[:HORIZON], dtype=np.float64)
        return chunk

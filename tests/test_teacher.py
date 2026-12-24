import numpy as np
import pytest

from pick_orange.kinematics import Kinematics
from pick_orange.teacher import HORIZON, HeldStill, Stall, Teacher

KINEMATICS = Kinematics()
REACH = np.array([0.0, 0.0, 0.0, 60.0, 0.0, 60.0])  # arm out, gripper open
FOLDED = np.array([0.0, -95.0, 95.0, 60.0, 0.0, 60.0])


def first_stall(joints, grip, last_row=1500):
    """query at which Stall fires and the rule; grip(i) = the gripper command of the 25 rows before query i"""
    stall = Stall(KINEMATICS, last_row)
    for i, q in enumerate(joints):
        why = stall.update(q, None if i == 0 else np.full(HORIZON, grip(i), dtype=float))
        if why:
            return i, why
    return None


def test_open_hand_in_one_place_is_a_stall_after_17_queries():
    assert first_stall([REACH] * 40, lambda i: 60) == (17, "open")


def test_opening_and_closing_on_nothing_is_a_stall_after_20_queries():
    joints = [np.r_[REACH[:5], 60.0 if i % 2 else 10.0] for i in range(40)]  # the jaw follows its command
    assert first_stall(joints, lambda i: 60 if i % 2 else 10) == (20, "idle")


def test_moving_arm_held_orange_and_late_rows_are_no_stall():
    sweep = [np.r_[8.0 * (i % 12), REACH[1:]] for i in range(59)]
    assert first_stall(sweep, lambda i: 60) is None
    held = [np.r_[REACH[:5], 30.0]] * 59  # 20 units above the command: something is in the jaw
    assert first_stall(held, lambda i: 10) is None
    assert first_stall([REACH] * 40, lambda i: 60, last_row=400) is None


def test_folded_arm_is_a_stall_only_after_it_has_been_out():
    assert first_stall([FOLDED] * 16, lambda i: 60) is None
    assert first_stall([REACH] + [FOLDED] * 10, lambda i: 60) == (4, "folded")


def test_held_still_fires_once_then_starts_over():
    held_still, held = HeldStill(KINEMATICS), np.r_[REACH[:5], 30.0]
    assert [q for q in range(40) if held_still.update(held, 10.0 if q else None)] == [17, 35]


class Policy:
    """answers every query with the same 50 rows"""

    image_keys = ["observation.images.front", "observation.images.wrist"]

    def __init__(self, name, rows):
        self.rows, self.asked = np.asarray(rows, dtype=np.float32), 0
        self.info = {"chunk_size": 50, "checkpoint": name}

    def reset(self):
        self.asked = 0

    def infer(self, joints, images):
        self.asked += 1
        return self.rows.copy()


def carry_and_release():
    rows = np.tile(REACH, (50, 1))
    rows[5:15, 5] = 10.0  # close
    rows[10:, 0] = 60.0  # move away, then open
    return rows


def test_recovery_policy_answers_from_the_stall_until_it_has_put_something_down():
    main, recovery = Policy("main", np.tile(REACH, (50, 1))), Policy("recovery", carry_and_release())
    teacher = Teacher(main, recovery, free_spot=False)
    for _ in range(17):
        assert np.array_equal(teacher.infer(REACH, {}), main.rows)
    assert np.array_equal(teacher.infer(REACH, {}), recovery.rows)  # query 17: the stall
    teacher.infer(REACH, {})  # the release is among the rows executed before this query; one more query passes
    assert (main.asked, recovery.asked) == (17, 2)
    teacher.infer(REACH, {})
    assert (main.asked, recovery.asked) == (18, 2)


def test_orange_held_in_one_place_is_let_go_of():
    closed = np.tile(np.r_[REACH[:5], 10.0], (50, 1)).astype(np.float32)
    teacher = Teacher(Policy("main", closed), Policy("recovery", closed), free_spot=False)
    held = np.r_[REACH[:5], 30.0]
    out = [teacher.infer(held, {}) for _ in range(18)]
    assert all(np.array_equal(chunk, closed) for chunk in out[:17])
    assert np.allclose(out[17][:3, 5], [15.3, 20.6, 25.9]) and out[17][-1, 5] == pytest.approx(55.7)
    assert np.array_equal(out[17][:, :5], closed[:, :5])

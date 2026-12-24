import numpy as np
import pytest

from pick_orange.kinematics import Kinematics
from pick_orange.placing import FREE_GAP, FREE_R, HORIZON, KEEP_R, PLATE_Z, Z_DOWN, FreeSpot, free_spot

HOLDING = np.array([0.0, 0.0, 0.0, 60.0, 0.0, 10.0])


def scene(offset, grip=30.0):
    """an orange is held, and the answer opens the hand right here; the plate centre lies `offset` cm away"""
    rule = FreeSpot(Kinematics())
    plate = rule.point(HOLDING)[:2] + np.asarray(offset, dtype=float)
    rule.seen = (plate, np.zeros((0, 2)))
    chunk = np.tile(HOLDING, (50, 1))
    chunk[10:, 5] = 60.0
    return rule, chunk, np.r_[HOLDING[:5], grip], plate


def test_opening_well_inside_the_plate_is_left_alone():
    rule, chunk, joints, _ = scene([2.0, 0.0])
    sent, record = rule.act(chunk, joints, HOLDING)
    assert sent is chunk and record["result"] == "kept"


def test_empty_hand_or_far_from_the_plate_is_not_a_placement():
    rule, chunk, joints, _ = scene([2.0, 0.0], grip=12.0)
    assert rule.act(chunk, joints, HOLDING)[1] is None
    rule, chunk, joints, _ = scene([30.0, 0.0])
    assert rule.act(chunk, joints, HOLDING)[1] is None


def test_opening_at_the_rim_is_moved_inside_and_the_hand_opens_there():
    rule, chunk, joints, plate = scene([9.0, 0.0])
    sent, record = rule.act(chunk, joints, HOLDING)
    assert record["result"] == "moved"
    rows = [sent[:HORIZON]]
    while len(rule.path):
        rows.append(rule.act(chunk, joints, rows[-1][-1])[0][:HORIZON])
    rows = np.concatenate(rows)
    at = rule.point(rows[int(np.flatnonzero(rows[:, 5] > 20)[0])])
    assert np.linalg.norm(at[:2] - plate) <= FREE_R + 0.2 < KEEP_R and abs(at[2] - PLATE_Z - Z_DOWN) < 0.2
    assert np.abs(np.diff(rows[:, :5], axis=0)).max() < 8  # no jump between rows


def test_free_spot_keeps_clear_of_the_oranges_in_the_plate():
    plate, oranges = np.zeros(2), np.array([[3.0, 0.0], [-2.0, 3.0]])
    at = free_spot(np.array([8.0, 0.0]), plate, oranges)
    assert np.linalg.norm(at) <= FREE_R and np.linalg.norm(oranges - at, axis=1).min() >= FREE_GAP


@pytest.mark.parametrize("image", [np.zeros((480, 640, 3), np.uint8), np.full((480, 640, 3), 200, np.uint8),
                                   np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)])
def test_a_picture_without_a_plate_is_no_view(image):
    rule = FreeSpot(Kinematics())
    rule.look(HOLDING, image)
    assert rule.seen is None

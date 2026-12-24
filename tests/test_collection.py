import json

import numpy as np
import pytest

from build_dataset import TASKS, segments
from pick_orange.human_grasps import HumanGrasps


def episode(folder, kind="pick", success=False, gave_up=None, plate_shift=0.0):
    """600 steps: the policy until 200, then a takeover that lifts orange 0 and rests it in the plate from step 300 on"""
    n = 600
    oranges = np.zeros((n, 3, 3))
    oranges[:, :, 0] = 0.5  # all beside the plate
    oranges[240:300, 0, 2] = 0.10
    oranges[300:, 0] = 0.0
    plate = np.zeros((n, 3))
    plate[290:, 0] = plate_shift
    oranges[300:, 0, 0] = plate_shift
    who = np.full(n, -1)
    who[200:330] = 0
    np.savez(folder / "rows.npz", joints=np.zeros((n, 6)), command=np.zeros((n, 6)), who=who, oranges=oranges, plate=plate,
             hand=np.full((n, 2, 3), 0.3))
    takeovers = [dict(kind=kind, orange=0, gave_up=gave_up)]
    (folder / "episode.json").write_text(json.dumps(dict(success=success, takeovers=takeovers)))
    return [(task, steps[0], steps[-1]) for task, steps, _ in segments(folder)]


def test_good_takeover_and_the_policys_own_steps_are_kept(tmp_path):
    assert episode(tmp_path) == [(TASKS["pick"], 200, 329), (TASKS["policy"], 0, 74), (TASKS["policy"], 330, 599)]


def test_takeover_that_gave_up_or_moved_the_plate_is_left_out(tmp_path):
    own = [(TASKS["policy"], 0, 74), (TASKS["policy"], 330, 599)]
    assert episode(tmp_path, gave_up="dropped the orange") == own
    assert episode(tmp_path, plate_shift=0.05) == own


def test_human_grasp_is_turned_to_the_orange(tmp_path):
    grasp = dict(episode=0, row=40, close_row=30, commands=[[10.0, 0, 0, 0, 0, 50]], joints=[[10.0, 0, 0, 0, 0, 50]],
                 first=[0.2, 0.0, 0.1], close=[0.3, 0.0, 0.0], reach=0.3, bearing=0.0)
    path = tmp_path / "grasps.json"
    path.write_text(json.dumps(dict(pan_axis=[0.0, 0.0], radians_per_pan=-0.02, near=[grasp], start=[])))
    grasps = HumanGrasps(path)
    found = grasps.fitting(np.array([0.3 * np.cos(0.4), 0.3 * np.sin(0.4), 0.0]), "near")
    assert found["commands"][0, 0] == pytest.approx(10.0 - 20.0)
    assert found["first"] == pytest.approx([0.2 * np.cos(0.4), 0.2 * np.sin(0.4), 0.1])
    assert grasps.fitting(np.array([0.35, 0.0, 0.0]), "near") is None  # 5 cm farther out than any grasp

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("lerobot")
from train import expand, lerobot_args, load_config  # noqa: E402

from pick_orange.sampling import TaskShareSampler  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
FIRST, END = [0, 100, 200, 220], [100, 200, 220, 240]  # demonstrations, own steps, two correction segments
GROUPS = [([0], 0.4), ([1], 0.1)]


def epoch(sampler):
    return np.array(list(sampler))


def test_shares_are_fixed_and_corrections_are_seen_once():
    s = TaskShareSampler(FIRST, END, groups=GROUPS, seed=0)
    e = epoch(s)
    assert len(s) == len(e) == 80 and s.group_draws == [32, 8]
    assert sorted(e[e >= 200]) == list(range(200, 240))
    assert ((e < 100).sum(), ((e >= 100) & (e < 200)).sum()) == (32, 8)
    assert len(set(e.tolist())) == 80  # enough frames: nothing is repeated
    assert set(epoch(s).tolist()) != set(e.tolist())  # a fresh subset every epoch


def test_group_with_too_few_frames_is_repeated_evenly():
    e = epoch(TaskShareSampler([0, 30], [30, 40], groups=[([1], 0.75)], seed=0))
    assert len(e) == 120 and np.bincount(e[e >= 30] - 30).tolist() == [9] * 10


def test_start_share_draws_more_of_the_first_frames():
    e = epoch(TaskShareSampler(FIRST, END, groups=GROUPS, start_rows=5, start_share=0.5, seed=0))
    rest = e[e >= 200]
    assert len(e) == 80 and len(rest) == 40 and (((rest - 200) % 20) < 5).sum() >= 20


def test_shares_must_leave_room_for_the_rest():
    with pytest.raises(ValueError):
        TaskShareSampler(FIRST, END, groups=[([0], 0.6), ([1], 0.4)], seed=0)


def test_configs():
    assert expand("0-2, 5,\n 7-8") == [0, 1, 2, 5, 7, 8]
    main, student = load_config(CONFIGS / "main.yaml"), load_config(CONFIGS / "student.yaml")
    assert len(expand(main["episodes"])) == 552 and len(expand(student["episodes"])) == 552 + 516
    assert student["lerobot"] == main["lerobot"] and main["lerobot"]["steps"] == 40000  # from baseline.yaml
    args = lerobot_args(load_config(CONFIGS / "recovery.yaml"), "x", 1)
    assert "--policy.chunk_size=50" in args and not any("dropout" in a for a in args)

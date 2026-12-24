import pytest

from pick_orange.stats import mcnemar, wilson_interval


def test_wilson_interval():
    lo, hi = wilson_interval(283, 300)
    assert (lo, hi) == (pytest.approx(0.911, abs=1e-3), pytest.approx(0.964, abs=1e-3))
    assert wilson_interval(0, 18)[0] == 0 and wilson_interval(50, 50)[1] == 1


def test_mcnemar():
    assert mcnemar(18, 9) == pytest.approx(0.122, abs=1e-3)
    assert mcnemar(108, 11) < 1e-3
    assert mcnemar(0, 0) == 1

"""Checks for recommending to a new user from a few picked items."""
import numpy as np
import pytest

from closet import FoldIn


@pytest.fixture
def rec():
    # Items 0 and 1 are bought together; items 0 and 2 look alike.
    I = np.array([[1, 0], [1, 0], [-1, 0], [0, -1]], dtype=np.float32)
    V = np.array([[1, 0], [0, 1], [1, 0], [0, -1]], dtype=np.float32)
    return FoldIn(I, np.zeros(4, dtype=np.float32), V)


def test_picked_items_are_never_recommended(rec):
    for w in (0, 0.5, 1):
        assert 0 not in rec.recommend([0], w, k=3)


def test_slider_ends_use_one_signal_each(rec):
    assert rec.recommend([0], w=0, k=1)[0] == 1  # bought together
    assert rec.recommend([0], w=1, k=1)[0] == 2  # looks alike


def test_popular_items_win_when_nothing_else_differs(rec):
    rec.I = np.zeros_like(rec.I)
    rec.b = np.array([0, 1, 5, 2], dtype=np.float32)
    assert list(rec.recommend([0], w=0, k=3)) == [2, 3, 1]

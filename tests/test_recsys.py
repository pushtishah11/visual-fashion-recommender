"""Checks for the data split, the ranking evaluation, and BPR training."""
import numpy as np
import pandas as pd
import pytest

from recsys import BPR, Dataset, Random, evaluate, metrics


def make_data(histories):
    """histories: {user: [items, oldest first]}"""
    rows = [(u, i, t) for u, items in histories.items() for t, i in enumerate(items)]
    return Dataset(pd.DataFrame(rows, columns=["user_id", "parent_asin", "timestamp"]))


class Fixed:
    """A model that gives every user the same scores."""

    def __init__(self, scores):
        self.s = np.asarray(scores, dtype=np.float32)

    def score(self, users):
        return np.tile(self.s, (len(users), 1))


def test_last_item_is_test_and_second_last_is_validation():
    d = make_data({"u1": ["a", "b", "c", "d"], "u2": ["d", "c", "b", "a"]})
    assert list(d.item_ids[d.test]) == ["d", "a"]
    assert list(d.item_ids[d.val]) == ["c", "b"]
    assert d.X.sum() == 4
    assert all(d.X[u, d.test[u]] == 0 and d.X[u, d.val[u]] == 0 for u in range(2))


def test_already_seen_items_are_not_ranked():
    d = make_data({"u1": ["a", "b", "c", "d"], "u2": ["a", "b", "c", "d"]})
    # a, b and c score higher than the test item d, but the user already has them
    ranks, n = evaluate(Fixed([9, 8, 7, 1]), d, "test")
    assert list(ranks) == [0, 0] and list(n) == [1, 1]


def test_ties_are_broken_at_random():
    # A model that scores everything the same must look random, not terrible.
    rng = np.random.default_rng(0)
    d = make_data({u: rng.choice(60, 4, replace=False) for u in range(2000)})
    ranks, n = evaluate(Fixed(np.zeros(d.n_items)), d)
    assert metrics(ranks, n)["AUC"] == pytest.approx(0.5, abs=0.03)


def test_metrics():
    m = metrics(np.array([0, 2, 10]), np.array([11, 11, 11]))
    assert m["AUC"] == pytest.approx((1 + 0.8 + 0) / 3)
    assert m["Recall@10"] == pytest.approx(2 / 3)
    assert m["NDCG@10"] == pytest.approx((1 + 1 / np.log2(4)) / 3)


def test_bpr_learns_group_taste():
    # Two groups of users who only buy from their own half of the catalogue.
    rng = np.random.default_rng(0)
    d = make_data({u: rng.choice(20, 8, replace=False) + 20 * (u % 2) for u in range(300)})
    bpr = BPR(d, dim=8, lr=0.02, reg=0.001, epochs=30, batch=256, verbose=False).fit()
    assert metrics(*evaluate(bpr, d))["AUC"] > metrics(*evaluate(Random(d), d))["AUC"] + 0.15

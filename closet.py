"""Recommendations for a brand-new user, from a handful of items they like.

BPR only learns a vector for users it was trained on. For someone new, we build
one from the items they picked: the average of those items' BPR factors, times
a scale tuned on the validation split. The visual side is the same CLIP
similarity used in the main analysis, so both can be blended the same way.
"""
import numpy as np


def zscore(s):
    """Standardise scores per row so two models can be mixed."""
    s = np.asarray(s, dtype=np.float32)
    return (s - s.mean(-1, keepdims=True)) / (s.std(-1, keepdims=True) + 1e-8)


class FoldIn:
    """Score items for any purchase history without retraining.

    I: item factors (n_items, dim)   b: item biases (n_items,)
    V: CLIP image vectors (n_items, 512)   w: visual weight in [0, 1]
    """

    def __init__(self, I, b, V, scale=1.0, w=0.0, data=None):
        self.I, self.b, self.V = I, b, V
        self.scale, self.w, self.data = scale, w, data
        self.name = f"New-user blend (w={w})"

    def collab(self, H):
        """H: (n_histories, n_items) row-normalised history weights."""
        return self.scale * (H @ self.I) @ self.I.T + self.b

    def visual(self, H):
        return (H @ self.V) @ self.V.T

    def blend(self, H, w):
        if w == 0:
            return zscore(self.collab(H))
        if w == 1:
            return zscore(self.visual(H))
        return (1 - w) * zscore(self.collab(H)) + w * zscore(self.visual(H))

    def score(self, users):
        """Interface used by recsys.evaluate: score each user from their
        training items only, ignoring the vector BPR learned for them. (Their
        items did help train the item factors, so this is slightly optimistic
        compared with a truly new user.)"""
        H = self.data.X[users]
        n = np.maximum(np.asarray(H.sum(1)).ravel(), 1)
        return self.blend(H.multiply(1 / n[:, None]).tocsr(), self.w)

    def recommend(self, liked, w, k=12):
        """Top-k item indices for a list of liked item indices."""
        H = np.zeros((1, len(self.b)), dtype=np.float32)
        H[0, liked] = 1 / len(liked)
        s = self.blend(H, w)[0]
        s[liked] = -np.inf
        return np.argsort(-s)[:k]

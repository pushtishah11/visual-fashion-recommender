"""Data split, evaluation protocol and baseline recommenders for Assignment 2.

Task: implicit-feedback next-item ranking. Every rating counts as an
interaction. For each user, the most recent interaction is the test item and
the second most recent is the validation item; everything earlier is training.

Each model exposes `score(users) -> np.ndarray of shape (len(users), n_items)`.
Higher score = recommended earlier. The evaluator ranks *all* items
(not a sampled subset), skipping items the user already interacted with.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


# ---------------------------------------------------------------- data split
class Dataset:
    def __init__(self, inter, clip_emb=None, clip_asins=None):
        inter = inter.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
        self.user_ids = np.array(sorted(inter.user_id.unique()))
        self.item_ids = np.array(sorted(inter.parent_asin.unique()))
        uidx = {u: k for k, u in enumerate(self.user_ids)}
        iidx = {i: k for k, i in enumerate(self.item_ids)}
        inter = inter.assign(u=inter.user_id.map(uidx), i=inter.parent_asin.map(iidx))
        self.n_users, self.n_items = len(self.user_ids), len(self.item_ids)

        # position from the end of each user's timeline: 0 = latest
        from_end = inter.groupby("u").cumcount(ascending=False)
        self.train = inter[from_end >= 2]
        self.val = inter[from_end == 1].set_index("u").i.sort_index().to_numpy()
        self.test = inter[from_end == 0].set_index("u").i.sort_index().to_numpy()

        self.X = sp.csr_matrix(
            (np.ones(len(self.train), dtype=np.float32), (self.train.u, self.train.i)),
            shape=(self.n_users, self.n_items))
        self.item_train_count = np.asarray(self.X.sum(0)).ravel()

        if clip_emb is not None:
            pos = {a: k for k, a in enumerate(clip_asins)}
            self.V = np.zeros((self.n_items, clip_emb.shape[1]), dtype=np.float32)
            for k, a in enumerate(self.item_ids):
                if a in pos:
                    self.V[k] = clip_emb[pos[a]]


# ---------------------------------------------------------------- evaluation
def evaluate(model, data, split="test", k=10, batch=4096):
    """Full-ranking evaluation. Returns per-user rank of the held-out item
    (0 = top) and the number of candidate items it was ranked among."""
    target = data.test if split == "test" else data.val
    rng = np.random.default_rng(0)
    ranks = np.empty(data.n_users, dtype=np.int64)
    n_cand = np.empty(data.n_users, dtype=np.int64)
    for s in range(0, data.n_users, batch):
        users = np.arange(s, min(s + batch, data.n_users))
        scores = np.asarray(model.score(users), dtype=np.float32).copy()
        # exclude already-seen items (train, plus the validation item at test time)
        seen = data.X[users]
        scores[seen.nonzero()] = -np.inf
        if split == "test":
            scores[np.arange(len(users)), data.val[users]] = -np.inf
        t = scores[np.arange(len(users)), target[users]]
        # ties are broken at random: the held-out item lands at a uniformly
        # random position among the items with exactly the same score
        greater = (scores > t[:, None]).sum(1)
        ties = (scores == t[:, None]).sum(1) - 1
        ranks[users] = greater + (rng.random(len(users)) * (ties + 1)).astype(np.int64)
        n_cand[users] = np.isfinite(scores).sum(1)
    return ranks, n_cand


def metrics(ranks, n_cand, k=10):
    hit = ranks < k
    return {
        "AUC": float(np.mean(1 - ranks / (n_cand - 1))),
        f"Recall@{k}": float(hit.mean()),
        f"NDCG@{k}": float(np.mean(np.where(hit, 1 / np.log2(ranks + 2), 0))),
    }


# ---------------------------------------------------------------- baselines
class Random:
    name = "Random"

    def __init__(self, data, seed=0):
        self.n, self.rng = data.n_items, np.random.default_rng(seed)

    def score(self, users):
        return self.rng.random((len(users), self.n))


class Popularity:
    """Recommend the items with the most training interactions."""
    name = "Popularity"

    def __init__(self, data):
        self.pop = data.item_train_count.astype(np.float32)

    def score(self, users):
        return np.broadcast_to(self.pop, (len(users), len(self.pop)))


class ItemJaccard:
    """Item-to-item collaborative filtering (course: Jaccard similarity).
    score(u, i) = sum over items j in u's history of Jaccard(i, j),
    where Jaccard is computed over the sets of users who interacted."""
    name = "Item-Jaccard"

    def __init__(self, data):
        X = data.X.astype(np.float32)
        co = (X.T @ X).tocoo()                       # |U_i ∩ U_j|
        n = data.item_train_count
        jac = co.data / (n[co.row] + n[co.col] - co.data)
        jac[co.row == co.col] = 0                    # no self-similarity
        self.J = sp.csr_matrix((jac.astype(np.float32), (co.row, co.col)),
                               shape=co.shape)
        self.X = data.X

    def score(self, users):
        return (self.X[users] @ self.J).toarray()


class VisualKNN:
    """Content-only baseline: a user's taste is the average CLIP embedding of
    the items they interacted with; items are ranked by cosine similarity.
    Needs no interaction data for the candidate item, so it works cold."""
    name = "CLIP visual similarity"

    def __init__(self, data):
        prof = data.X @ data.V
        self.P = prof / (np.linalg.norm(prof, axis=1, keepdims=True) + 1e-8)
        self.V = data.V

    def score(self, users):
        return self.P[users] @ self.V.T


# ---------------------------------------------------------------- BPR-MF
class BPRModule(torch.nn.Module):
    def __init__(self, n_users, n_items, dim):
        super().__init__()
        self.U = torch.nn.Embedding(n_users, dim)
        self.I = torch.nn.Embedding(n_items, dim)
        self.b = torch.nn.Embedding(n_items, 1)
        for e in (self.U, self.I):
            torch.nn.init.normal_(e.weight, std=0.01)
        torch.nn.init.zeros_(self.b.weight)

    def forward(self, u, i):
        return (self.U(u) * self.I(i)).sum(-1) + self.b(i).squeeze(-1)

    def all_scores(self, u):
        return self.U(u) @ self.I.weight.T + self.b.weight.T

    def reg(self, u, i, j):
        return self.U(u).pow(2).sum() + self.I(i).pow(2).sum() + self.I(j).pow(2).sum()


class VBPRModule(BPRModule):
    """VBPR (He & McAuley, AAAI 2016): BPR-MF plus a visual term.

    score(u, i) = b_i + <gamma_u, gamma_i>          (collaborative part)
                + <theta_u, E f_i> + <beta', f_i>   (visual part)

    f_i is the frozen 512-d CLIP embedding of item i's image, E projects it to
    a small 'visual style' space, theta_u is the user's taste in that space and
    beta' is a global visual bias. Because E and beta' are shared across all
    items, an item with few or no interactions still gets a meaningful score
    from its image.
    """

    def __init__(self, n_users, n_items, dim, V, vdim, reg_v=1.0):
        super().__init__(n_users, n_items, dim)
        self.reg_v = reg_v   # extra penalty on the shared visual weights, relative to reg
        self.register_buffer("F", torch.as_tensor(V))
        self.T = torch.nn.Embedding(n_users, vdim)
        self.E = torch.nn.Linear(V.shape[1], vdim, bias=False)
        self.bv = torch.nn.Linear(V.shape[1], 1, bias=False)
        torch.nn.init.normal_(self.T.weight, std=0.01)
        torch.nn.init.normal_(self.E.weight, std=0.01)
        torch.nn.init.zeros_(self.bv.weight)

    def forward(self, u, i):
        f = self.F[i]
        return (super().forward(u, i) + (self.T(u) * self.E(f)).sum(-1)
                + self.bv(f).squeeze(-1))

    def all_scores(self, u):
        return (super().all_scores(u) + self.T(u) @ self.E(self.F).T
                + self.bv(self.F).T)

    def reg(self, u, i, j):
        # E and beta' are shared by every item, so they are penalised once per
        # batch example (scaled by reg_v) rather than per item.
        return (super().reg(u, i, j) + self.T(u).pow(2).sum()
                + self.reg_v * len(u) * (self.E.weight.pow(2).sum()
                                         + self.bv.weight.pow(2).sum()))


class BPR:
    """Bayesian Personalized Ranking with matrix factorisation
    (Rendle et al. 2009), optimising P(user prefers seen item i over unseen j)."""
    name = "BPR-MF"

    # defaults chosen on the validation split (see notebook, section 3)
    def __init__(self, data, dim=64, lr=2e-3, reg=0.05, epochs=40, batch=4096,
                 seed=0, verbose=True, module=None):
        torch.manual_seed(seed)
        self.data, self.rng = data, np.random.default_rng(seed)
        self.m = module or BPRModule(data.n_users, data.n_items, dim)
        self.opt = torch.optim.Adam(self.m.parameters(), lr=lr)
        self.reg, self.epochs, self.batch, self.verbose = reg, epochs, batch, verbose
        self.history = []

    def _reg(self, u, i, j):
        return self.m.reg(u, i, j)

    def fit(self, eval_every=5):
        """Train, keeping the weights with the best validation NDCG@10."""
        tu = torch.tensor(self.data.train.u.to_numpy())
        ti = torch.tensor(self.data.train.i.to_numpy())
        best, best_state = -1, None
        for ep in range(1, self.epochs + 1):
            self.m.train()
            perm = torch.randperm(len(tu))
            total = 0.0
            for s in range(0, len(tu), self.batch):
                idx = perm[s:s + self.batch]
                u, i = tu[idx], ti[idx]
                j = torch.randint(0, self.data.n_items, (len(idx),))
                x = self.m(u, i) - self.m(u, j)
                loss = -torch.nn.functional.logsigmoid(x).sum()
                loss = (loss + self.reg * self._reg(u, i, j)) / len(idx)
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                total += loss.item() * len(idx)
            if ep % eval_every == 0 or ep == self.epochs:
                val = metrics(*evaluate(self, self.data, "val"))
                self.history.append({"epoch": ep, "loss": total / len(tu), **val})
                if self.verbose:
                    print(f"epoch {ep:3d}  loss {total / len(tu):.4f}  "
                          f"val NDCG@10 {val['NDCG@10']:.4f}  val AUC {val['AUC']:.4f}")
                if val["NDCG@10"] > best:
                    best = val["NDCG@10"]
                    best_state = {k: v.clone() for k, v in self.m.state_dict().items()}
        self.m.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def score(self, users):
        self.m.eval()
        return self.m.all_scores(torch.as_tensor(users)).numpy()


def VBPR(data, dim=64, vdim=32, reg_v=1.0, init_from=None, **kw):
    """BPR trainer wrapped around the VBPR scoring module.

    init_from: a trained BPR model whose user/item factors and item biases are
    copied in as a warm start, so training only has to learn what the image
    adds on top of the collaborative signal."""
    module = VBPRModule(data.n_users, data.n_items, dim, data.V, vdim, reg_v)
    if init_from is not None:
        module.load_state_dict(init_from.m.state_dict(), strict=False)
    m = BPR(data, dim=dim, module=module, **kw)
    m.name = "VBPR (BPR + CLIP)"
    return m


class Blend:
    """Simple late-fusion hybrid: standardise each model's scores per user,
    then score = (1 - w) * collaborative + w * visual. w is tuned on validation."""

    def __init__(self, collab, visual, w):
        self.collab, self.visual, self.w = collab, visual, w
        self.name = f"Blend BPR + CLIP (w={w})"

    @staticmethod
    def _z(s):
        s = np.asarray(s, dtype=np.float32)
        return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-8)

    def score(self, users):
        return ((1 - self.w) * self._z(self.collab.score(users))
                + self.w * self._z(self.visual.score(users)))

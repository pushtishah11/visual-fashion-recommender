"""Train BPR, tune the new-user scale on validation, and save what app.py needs.

Output, small enough to commit so the app runs without the full dataset:
  app_data/closet.npz   item factors, item biases, CLIP vectors, scale (half precision)
  app_data/items.csv    item id, title, image link (same row order)
"""
import os

import numpy as np
import pandas as pd

from closet import FoldIn
from recsys import BPR, Dataset, Popularity, evaluate, metrics


def main():
    inter = pd.read_csv("data/interactions.csv")
    emb = np.load("data/clip_embeddings.npy")
    with open("data/clip_asins.txt") as f:
        asins = f.read().split("\n")
    data = Dataset(inter, emb, asins)

    bpr = BPR(data, epochs=40).fit(eval_every=2)
    I = bpr.m.I.weight.detach().numpy()
    b = bpr.m.b.weight.detach().numpy().ravel()

    print("\nnew-user scale (validation)")
    best, scale = -1, None
    for s in [0, 0.5, 1, 2, 4, 8, 16]:
        m = metrics(*evaluate(FoldIn(I, b, data.V, s, data=data), data, "val"))
        print(f"  scale {s:>4}:", {k: round(v, 4) for k, v in m.items()})
        if m["NDCG@10"] > best:
            best, scale = m["NDCG@10"], s
    print("chosen scale:", scale)

    print("\ntest")
    models = [Popularity(data), bpr] + [
        FoldIn(I, b, data.V, scale, w, data) for w in (0, 0.1, 0.5)]
    for m in models:
        r = metrics(*evaluate(m, data, "test"))
        print(f"  {m.name:<26}", {k: round(v, 4) for k, v in r.items()})

    save(I, b, data, scale)


def save(I, b, data, scale):
    os.makedirs("app_data", exist_ok=True)
    np.savez_compressed("app_data/closet.npz", I=I.astype(np.float16), b=b.astype(np.float16),
                        V=data.V.astype(np.float16), scale=scale)
    items = pd.read_csv("data/items.csv").drop_duplicates("parent_asin").set_index("parent_asin")
    items.reindex(data.item_ids)[["title", "image_url"]].to_csv("app_data/items.csv")


if __name__ == "__main__":
    main()

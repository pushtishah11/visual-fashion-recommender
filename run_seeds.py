"""Retrain the learned models with several random seeds to see how much the
test metrics move. The data sample and split stay the same.

Output: results/seeds.csv (one row per seed and model)
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

from recsys import BPR, VBPR, Blend, Dataset, VisualKNN, evaluate, metrics


def main(n_seeds=5):
    inter = pd.read_csv("data/interactions.csv")
    with open("data/clip_asins.txt") as f:
        asins = f.read().split("\n")
    data = Dataset(inter, np.load("data/clip_embeddings.npy"), asins)
    rare = data.item_train_count[data.test] <= 5
    visual = VisualKNN(data)

    os.makedirs("results", exist_ok=True)
    rows = []
    for seed in range(n_seeds):
        bpr = BPR(data, epochs=40, seed=seed, verbose=False).fit(eval_every=2)
        torch.manual_seed(seed)  # VBPR's weights are created before BPR sets the seed
        vbpr = VBPR(data, reg_v=0.01, epochs=40, seed=seed, verbose=False).fit(eval_every=2)
        for m in (bpr, vbpr, Blend(bpr, visual, 0.1), Blend(bpr, visual, 0.5)):
            ranks, n = evaluate(m, data, "test")
            rows.append({"seed": seed, "model": m.name, **metrics(ranks, n),
                         "AUC rare": metrics(ranks[rare], n[rare])["AUC"]})
            print(rows[-1], flush=True)
        pd.DataFrame(rows).round(5).to_csv("results/seeds.csv", index=False)

    summary = pd.DataFrame(rows).drop(columns="seed").groupby("model", sort=False)
    print(summary.agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)

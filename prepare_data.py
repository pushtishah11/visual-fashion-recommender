"""Build the working dataset for Assignment 2.

Steps
1. Load the Amazon Reviews 2023 Clothing, Shoes & Jewelry 5-core ratings.
2. Keep the N_ITEMS most-rated items and re-apply a 5-core filter, then
   randomly sample N_USERS users and filter again (users >= 5 ratings,
   items >= 3). Sampling users thins out each item's history, so the result
   still has many sparsely-rated items for the cold-start analysis.
3. Stream the (4 GB) item metadata file from the server and keep only the
   items in our sample, so the full file never has to be stored on disk.

Outputs (in data/):
  interactions.csv  user_id, parent_asin, rating, timestamp
  items.csv         parent_asin, title, main_category, store, price,
                    average_rating, rating_number, image_url
"""
import gzip
import io
import json
import sys
import urllib.request

import numpy as np
import pandas as pd

SEED = 158
N_ITEMS = 20000
N_USERS = int(sys.argv[1]) if len(sys.argv) > 1 else 60000
K_USER, K_ITEM = 5, 3
META_URL = ("https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/"
            "raw/meta_categories/meta_Clothing_Shoes_and_Jewelry.jsonl.gz")


def k_core(df, k_user, k_item):
    """Repeatedly drop users/items below the minimum interaction counts."""
    while True:
        n = len(df)
        df = df[df["user_id"].map(df["user_id"].value_counts()) >= k_user]
        df = df[df["parent_asin"].map(df["parent_asin"].value_counts()) >= k_item]
        if len(df) == n:
            return df


def main():
    df = pd.read_csv("data/clothing_5core.csv.gz")
    print("full 5-core:", len(df), "ratings,", df.user_id.nunique(), "users,",
          df.parent_asin.nunique(), "items")

    df = df.drop_duplicates(["user_id", "parent_asin"], keep="last")
    top_items = df["parent_asin"].value_counts().index[:N_ITEMS]
    pool = k_core(df[df["parent_asin"].isin(top_items)], 5, 5)

    rng = np.random.default_rng(SEED)
    users = pool["user_id"].unique()
    keep = set(rng.choice(users, size=min(N_USERS, len(users)), replace=False))
    sub = k_core(pool[pool["user_id"].isin(keep)], K_USER, K_ITEM)
    print(f"sample (top {N_ITEMS} items, {N_USERS} users):", len(sub), "ratings,",
          sub.user_id.nunique(), "users,", sub.parent_asin.nunique(), "items")
    sub.to_csv("data/interactions.csv", index=False)

    wanted = set(sub["parent_asin"])
    rows = []
    print("streaming metadata ...")
    with urllib.request.urlopen(META_URL) as resp:
        with gzip.GzipFile(fileobj=resp) as gz:
            for i, line in enumerate(io.TextIOWrapper(gz, encoding="utf-8")):
                if i % 1_000_000 == 0:
                    print(f"  {i:,} lines read, {len(rows):,} items kept", flush=True)
                # cheap pre-check before full JSON parse
                start = line.find('"parent_asin": "')
                if start < 0:
                    continue
                asin = line[start + 16:line.find('"', start + 16)]
                if asin not in wanted:
                    continue
                m = json.loads(line)
                imgs = m.get("images") or []
                main_img = next((im for im in imgs if im.get("variant") == "MAIN"),
                                imgs[0] if imgs else {})
                rows.append({
                    "parent_asin": asin,
                    "title": m.get("title"),
                    "main_category": m.get("main_category"),
                    "store": m.get("store"),
                    "price": m.get("price"),
                    "average_rating": m.get("average_rating"),
                    "rating_number": m.get("rating_number"),
                    "image_url": main_img.get("large") or main_img.get("thumb"),
                })
    items = pd.DataFrame(rows).drop_duplicates("parent_asin")
    items.to_csv("data/items.csv", index=False)
    print("metadata found for", len(items), "of", len(wanted), "items;",
          items.image_url.notna().sum(), "have an image URL")


if __name__ == "__main__":
    main()

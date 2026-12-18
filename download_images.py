"""Download one main product image per item into data/images/<parent_asin>.jpg.

Images are resized to at most 256px on the long side to save disk space
(CLIP only needs 224px). Already-downloaded images are skipped, so the
script can be re-run safely. Prints how many image links worked.
"""
import io
import os
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

OUT = "data/images"
os.makedirs(OUT, exist_ok=True)
session = requests.Session()
session.headers["User-Agent"] = "visual-fashion-recommender/1.0"


def fetch(row):
    asin, url = row
    path = os.path.join(OUT, f"{asin}.jpg")
    if os.path.exists(path):
        return "ok"
    if not isinstance(url, str):
        return "no_url"
    try:
        r = session.get(url, timeout=15)
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
        img.thumbnail((256, 256))
        img.save(path, quality=90)
        return "ok"
    except Exception:
        return "failed"


def main():
    items = pd.read_csv("data/items.csv")
    rows = list(zip(items.parent_asin, items.image_url))
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(tqdm(pool.map(fetch, rows), total=len(rows)))
    print(pd.Series(results).value_counts())


if __name__ == "__main__":
    main()

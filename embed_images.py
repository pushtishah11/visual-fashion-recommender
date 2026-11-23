"""Compute a CLIP image embedding for every downloaded product image.

Uses OpenCLIP ViT-B/32 (LAION-2B weights) on the Mac GPU (MPS) when
available. Embeddings are L2-normalised so a dot product is cosine
similarity.

Outputs:
  data/clip_embeddings.npy   float32 array, shape (n_items, 512)
  data/clip_asins.txt        one parent_asin per line, same row order
"""
import os

import numpy as np
import open_clip
import torch
from PIL import Image
from tqdm import tqdm

IMG_DIR = "data/images"
BATCH = 128
device = "mps" if torch.backends.mps.is_available() else "cpu"

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device)
model.eval()

asins = sorted(f[:-4] for f in os.listdir(IMG_DIR) if f.endswith(".jpg"))
chunks = []
with torch.no_grad():
    for i in tqdm(range(0, len(asins), BATCH)):
        batch = torch.stack([
            preprocess(Image.open(os.path.join(IMG_DIR, a + ".jpg")).convert("RGB"))
            for a in asins[i:i + BATCH]]).to(device)
        emb = model.encode_image(batch)
        chunks.append(torch.nn.functional.normalize(emb, dim=-1).float().cpu().numpy())

emb = np.concatenate(chunks)
np.save("data/clip_embeddings.npy", emb)
with open("data/clip_asins.txt", "w") as f:
    f.write("\n".join(asins))
print("saved", emb.shape, "embeddings using", device)

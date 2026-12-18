"""Closet: pick a few items you like and get recommendations.

Run `python train_closet.py` once, then `streamlit run app.py`.
"""
import os

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from closet import FoldIn

st.set_page_config(page_title="Closet", page_icon="👗", layout="wide")
COLS = 6


@st.cache_resource
def load_recommender():
    z = np.load("data/closet.npz")
    items = (pd.read_csv("data/items.csv").drop_duplicates("parent_asin")
             .set_index("parent_asin").reindex(z["item_ids"]))
    return FoldIn(z["I"], z["b"], z["V"], float(z["scale"])), items


@st.cache_resource
def load_clip():
    import open_clip
    name, weights = "ViT-B-32", "laion2b_s34b_b79k"
    model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=weights)
    return model.eval(), preprocess, open_clip.get_tokenizer(name)


@torch.no_grad()
def embed(text=None, photo=None):
    model, preprocess, tokenizer = load_clip()
    if photo is not None:
        v = model.encode_image(preprocess(photo.convert("RGB")).unsqueeze(0))
    else:
        v = model.encode_text(tokenizer([f"a photo of {text}"]))
    return torch.nn.functional.normalize(v, dim=-1).numpy()[0]


def toggle(i):
    liked = st.session_state.liked
    if i in liked:
        liked.remove(i)
    else:
        liked.append(i)


def grid(indices, items, key):
    """Product cards with an add/remove button."""
    for start in range(0, len(indices), COLS):
        for col, i in zip(st.columns(COLS), indices[start:start + COLS]):
            i = int(i)
            row = items.iloc[i]
            path = f"data/images/{items.index[i]}.jpg"
            with col.container(border=True):
                if os.path.exists(path):
                    img = Image.open(path)
                    square = Image.new("RGB", (256, 256), "white")
                    square.paste(img, ((256 - img.width) // 2, (256 - img.height) // 2))
                    st.image(square)
                title = str(row.title)
                st.caption(title if len(title) <= 45 else title[:44] + "…")
                on = i in st.session_state.liked
                st.button("Remove" if on else "Add", key=f"{key}-{i}", on_click=toggle,
                          args=(i,), width="stretch")


if not os.path.exists("data/closet.npz"):
    st.error("Run `python train_closet.py` first to create data/closet.npz.")
    st.stop()

rec, items = load_recommender()
st.session_state.setdefault("liked", [])
liked = st.session_state.liked

st.title("Closet")
st.write("Find a few things you like, add them, and get recommendations.")

left, right = st.columns([2, 1])
query = left.text_input("Describe something", placeholder="red floral summer dress")
upload = right.file_uploader("Or use a photo", type=["jpg", "jpeg", "png", "webp"])

if upload or query.strip():
    with st.spinner("Searching…"):
        v = embed(photo=Image.open(upload)) if upload else embed(text=query.strip())
    st.subheader("Looks like your photo" if upload else f"Results for “{query.strip()}”")
    grid(np.argsort(-(rec.V @ v))[:COLS * 2], items, "search")
elif not liked:
    st.subheader("Popular items to start with")
    grid(np.argsort(-rec.b)[:COLS * 2], items, "popular")

if liked:
    st.divider()
    st.subheader(f"Your closet ({len(liked)})")
    grid(list(liked), items, "closet")

    st.divider()
    st.subheader("Recommended for you")
    w = st.slider("What should matter more?", 0, 100, 30, 5, format="%d%% looks",
                  help="0% uses only what similar shoppers bought. 100% uses only how "
                       "items look.") / 100
    grid(rec.recommend(liked, w), items, "rec")

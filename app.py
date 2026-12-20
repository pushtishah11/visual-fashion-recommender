"""Closet: pick a few items you like and get recommendations.

Run with `streamlit run app.py`. The data it needs is in app_data/, built by
train_closet.py. Product photos are loaded from their original Amazon links.
"""
import html

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from closet import FoldIn

st.set_page_config(page_title="Closet", page_icon="👗", layout="wide")
COLS = 6
EXAMPLES = ["red floral summer dress", "chunky winter boots", "vintage denim jacket",
            "gold hoop earrings"]
# Left out of the opening screen only; still searchable and recommendable.
SKIP_AT_START = r"(?i)bikini|brief|panty|panties|underwear|bra\b|thong|boxer|lingerie|satan|funny"

# Streamlit stacks columns on phones, which would show one product per row.
PHONE_CSS = """<style>
@media (max-width: 640px) {
  [class*="st-key-grid-"] [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: 0.5rem; }
  [class*="st-key-grid-"] [data-testid="stColumn"] {
    flex: 0 0 calc(50% - 0.25rem); min-width: 0; width: calc(50% - 0.25rem);
  }
}
</style>"""


@st.cache_resource
def load_recommender():
    z = np.load("app_data/closet.npz")
    I, b, V = (z[k].astype(np.float32) for k in ("I", "b", "V"))
    items = pd.read_csv("app_data/items.csv", index_col="parent_asin")
    return FoldIn(I, b, V, float(z["scale"])), items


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
        v = model.encode_image(preprocess(photo).unsqueeze(0))
    else:
        v = model.encode_text(tokenizer([f"a photo of {text}"]))
    return torch.nn.functional.normalize(v, dim=-1).numpy()[0]


def toggle(i):
    liked = st.session_state.liked
    if i in liked:
        liked.remove(i)
    else:
        liked.append(i)


def clear_closet():
    st.session_state.liked = []


def search_for(text):
    st.session_state.query = text


def grid(indices, items, key):
    """Product cards with an add/remove button."""
    with st.container(key=f"grid-{key}"):
        for start in range(0, len(indices), COLS):
            for col, i in zip(st.columns(COLS), indices[start:start + COLS]):
                i = int(i)
                row = items.iloc[i]
                title = str(row.title)
                with col.container(border=True):
                    if isinstance(row.image_url, str):
                        st.markdown(
                            f'<img src="{html.escape(row.image_url)}" alt="{html.escape(title)}" '
                            'loading="lazy" style="width:100%;aspect-ratio:1;object-fit:contain;'
                            'background:white;border-radius:8px">', unsafe_allow_html=True)
                    st.caption(title if len(title) <= 45 else title[:44] + "…")
                    on = i in st.session_state.liked
                    st.button("Remove" if on else "Add", key=f"{key}-{i}", on_click=toggle,
                              args=(i,), width="stretch")


rec, items = load_recommender()
st.session_state.setdefault("liked", [])
liked = st.session_state.liked

st.html(PHONE_CSS)
st.title("Closet")
st.write("Find a few things you like, add them, and get recommendations.")

left, right = st.columns([2, 1])
query = left.text_input("Describe something", placeholder="red floral summer dress",
                        key="query")
upload = right.file_uploader("Or use a photo", type=["jpg", "jpeg", "png", "webp"])

if not upload and not query.strip():
    with st.container(horizontal=True):
        for text in EXAMPLES:
            st.button(text, key=f"example-{text}", on_click=search_for, args=(text,))

photo = None
if upload:
    try:
        photo = Image.open(upload).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("That file couldn't be read as a photo. Try a JPG or PNG.")

if photo or query.strip():
    with st.spinner("Searching…"):
        v = embed(photo=photo) if photo else embed(text=query.strip())
    st.subheader("Looks like your photo" if photo else f"Results for “{query.strip()}”")
    grid(np.argsort(-(rec.V @ v))[:COLS * 2], items, "search")
elif not liked:
    st.subheader("Popular items to start with")
    skip = items.title.str.contains(SKIP_AT_START).to_numpy()
    grid(np.argsort(np.where(skip, np.inf, -rec.b))[:COLS * 2], items, "popular")

if liked:
    st.divider()
    st.subheader(f"Your closet ({len(liked)})")
    st.button("Clear closet", on_click=clear_closet)
    grid(list(liked), items, "closet")

    st.divider()
    st.subheader("Recommended for you")
    w = st.slider("What should matter more?", 0, 100, 30, 5, format="%d%% looks",
                  help="0% uses only what similar shoppers bought. 100% uses only how "
                       "items look.") / 100
    grid(rec.recommend(liked, w), items, "rec")

# Visually-Aware Fashion Recommender

**[Try the live demo](https://closet-fashion-recommender.streamlit.app)** (it may take a minute to wake up)

Does knowing what a product *looks like* improve clothing recommendations? This project combines
collaborative filtering with CLIP image embeddings on Amazon fashion data, and measures where images
help and where they don't.

**Short answer:** images help most for items with little purchase history, where collaborative
filtering ranks the right item worse than random. Adding more visual weight costs top-10 accuracy.

![Nearest neighbours in CLIP space](figures/clip_neighbours.png)

## Closet, the demo app

[Open Closet](https://closet-fashion-recommender.streamlit.app). Search by text or photo, add a few things you like, and get recommendations. A slider sets how much
looks matter compared with what similar shoppers bought.

![Closet app](figures/closet.jpg)

The models are trained on known users, so for a new visitor the app averages the BPR factors of the
items they pick. On the test set, scoring users only from their items this way nearly matches the
fully trained model:

| Model | AUC | Recall@10 | NDCG@10 |
|---|---|---|---|
| BPR, trained user vectors | 0.725 | 0.0287 | 0.0209 |
| From picked items only | 0.730 | 0.0285 | 0.0207 |

These users' items also helped train the item factors, so a truly new visitor may do slightly worse.

## Results

Each user's most recent item is held out and ranked against every item they haven't interacted with
(about 20,000).

| Model | AUC | Recall@10 | NDCG@10 | AUC, rarely bought items* |
|---|---|---|---|---|
| Popularity | 0.664 | 0.0252 | 0.0193 | 0.072 |
| CLIP similarity only | 0.620 | 0.0052 | 0.0027 | **0.602** |
| BPR matrix factorization | 0.725 | **0.0287** | **0.0209** | 0.237 |
| VBPR (BPR + CLIP features) | 0.725 | 0.0246 | 0.0171 | 0.355 |
| Blend, 10% visual | 0.732 | 0.0277 | 0.0190 | 0.258 |
| Blend, 50% visual | **0.734** | 0.0134 | 0.0070 | 0.417 |

\* Held-out items with 0–5 training interactions (5,995 test cases). 0.5 is random.

- **BPR is best for top-10 accuracy**, but only modestly beats popularity on data this sparse.
- **CLIP similarity is the only model above random on rarely bought items.**
- **VBPR did not beat BPR overall.** It improves rarely bought items but loses some top-10 accuracy.

![AUC by item history](figures/cold_start.png)

### Do the results hold up?

The table above is one training run. Retraining with five random seeds (mean ± standard deviation)
gives the same order of models every time, for both NDCG@10 and rarely bought items:

| Model | AUC | Recall@10 | NDCG@10 | AUC, rarely bought items |
|---|---|---|---|---|
| BPR matrix factorization | 0.725 ± 0.001 | 0.0284 ± 0.0003 | 0.0207 ± 0.0001 | 0.239 ± 0.003 |
| VBPR (BPR + CLIP features) | 0.725 ± 0.000 | 0.0247 ± 0.0002 | 0.0173 ± 0.0001 | 0.355 ± 0.002 |
| Blend, 10% visual | 0.732 ± 0.001 | 0.0274 ± 0.0004 | 0.0186 ± 0.0004 | 0.261 ± 0.003 |
| Blend, 50% visual | 0.734 ± 0.000 | 0.0132 ± 0.0002 | 0.0069 ± 0.0001 | 0.418 ± 0.002 |

Popularity has no training randomness and scores 0.0193 NDCG@10, so only BPR beats it on that metric.

### The tradeoff

Increasing the visual weight on the validation set:

![Blend weight tradeoff](figures/tradeoff.png)

### Example recommendations

![Example recommendations](figures/recommendations.png)

## Data

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (McAuley Lab, UCSD), *Clothing, Shoes &
Jewelry*. The 23.1M-rating 5-core file is sampled down to 449,912 interactions over 19,934 items, and
19,929 product images are embedded with OpenCLIP ViT-B/32. The data isn't included in this repo; the
scripts below rebuild it. `app_data/` holds only model vectors, product titles and image links.

## Code

| File | What it does |
|---|---|
| [`workbook.ipynb`](workbook.ipynb) | Full analysis with outputs: EDA, tuning, evaluation, related work |
| [`recsys.py`](recsys.py) | Dataset split, full-ranking evaluation, and all models (BPR and VBPR in PyTorch) |
| [`prepare_data.py`](prepare_data.py) | Filters and samples the ratings, streams the item metadata |
| [`download_images.py`](download_images.py) | Downloads one product image per item |
| [`embed_images.py`](embed_images.py) | Computes the CLIP embeddings |
| [`closet.py`](closet.py) | Recommendations for new users from a few liked items |
| [`train_closet.py`](train_closet.py) | Trains, tunes and evaluates the new-user model, then saves it |
| [`app.py`](app.py) | The Closet app (Streamlit) |
| [`run_seeds.py`](run_seeds.py) | Retrains the models with several seeds |
| [`tests/`](tests) | Tests for the evaluation, models and app, run on every push |
| [`make_notebook.py`](make_notebook.py) | Generates `workbook.ipynb` without outputs |

## Run the app

Everything the app needs is in `app_data/`, so there's no dataset to download. The first search
downloads the CLIP model (about 600 MB). Product photos load from their original Amazon links.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Rebuild everything

```bash
pip install -r requirements-analysis.txt
mkdir -p data
curl -L -o data/clothing_5core.csv.gz https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/rating_only/Clothing_Shoes_and_Jewelry.csv.gz
python prepare_data.py      # streams about 4 GB of metadata
python download_images.py
python embed_images.py      # uses the Apple GPU if available, otherwise CPU
jupyter lab workbook.ipynb   # the analysis

python run_seeds.py          # optional, about 45 minutes on a laptop
python train_closet.py       # retrains the app's model, a few minutes on a laptop
```

## Limitations

- One random sample of users. The five seeds cover training randomness, not a different sample.
- Limited to the 20,000 most-rated items, so truly new items are rare.
- CLIP features are generic and were not fine-tuned on fashion.

## References

- He & McAuley, *VBPR: Visual Bayesian Personalized Ranking from Implicit Feedback*, AAAI 2016
- Rendle et al., *BPR: Bayesian Personalized Ranking from Implicit Feedback*, UAI 2009
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021
- Hou et al., *Bridging Language and Items for Retrieval and Recommendation*, 2024

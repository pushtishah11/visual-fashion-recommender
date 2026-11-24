"""Generate the workbook.ipynb skeleton (sections follow the assignment rubric)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

nb.cells = [
    md("# Visually-Aware Fashion Recommendation\n"
       "CSE 158/258 Assignment 2\n\n"
       "**Question:** does adding what a product *looks like* (CLIP image embeddings) "
       "to collaborative filtering improve clothing recommendations, especially for "
       "items with little purchase history?\n\n"
       "Sections follow the rubric: (1) predictive task, (2) data & EDA, "
       "(3) modeling, (4) evaluation, (5) related work."),

    code("import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\n"
         "from PIL import Image\n\n"
         "plt.rcParams['figure.dpi'] = 110\nSEED = 158\nrng = np.random.default_rng(SEED)"),

    md("## 1. Predictive task\n"
       "**Task:** implicit-feedback *next-item ranking*. Given everything a user has "
       "rated so far, rank all ~20k clothing items so that the item they interact with "
       "next appears as high as possible. Every rating counts as an interaction "
       "(we predict *what* a user buys/reviews, not the star rating).\n\n"
       "**Split (leave-last-out by time):** for each user, the most recent interaction "
       "is the test item, the second most recent is the validation item, the rest is "
       "training. This mimics deployment: we only use the past to predict the future. "
       "All hyperparameters are chosen on validation; test is used once at the end.\n\n"
       "**Metrics** (full ranking over every item the user hasn't seen, ties broken at random):\n"
       "- **AUC**: probability the held-out item is ranked above a random unseen item "
       "(overall ranking quality; the BPR objective optimises this directly).\n"
       "- **Recall@10**: was the held-out item in the top 10? (what a user would actually see).\n"
       "- **NDCG@10**: like Recall@10 but rewards ranking it higher within the top 10.\n\n"
       "**Baselines:** random, popularity, item-to-item Jaccard, BPR matrix factorisation, "
       "and a content-only CLIP visual-similarity model.\n\n"
       "**Validity checks:** compare against trivial baselines, check results separately "
       "for *cold* (few training interactions) vs. *warm* items, and inspect "
       "recommendations visually."),

    md("## 2. Data: collection, pre-processing and exploratory analysis\n"
       "**Source:** Amazon Reviews 2023 (Hou et al., McAuley Lab), category "
       "*Clothing, Shoes & Jewelry*, official 5-core ratings file "
       "(23.1M ratings, 2.52M users, 715k items).\n\n"
       "**Pre-processing** (`prepare_data.py`): keep the 20,000 most-rated items, "
       "5-core filter, randomly sample 60,000 users, then re-filter "
       "(users >= 5 ratings, items >= 3). Item metadata and the main product image "
       "were fetched for every remaining item (`download_images.py`)."),

    code("inter = pd.read_csv('data/interactions.csv')\n"
         "items = pd.read_csv('data/items.csv')\n"
         "print(f'{len(inter):,} interactions | {inter.user_id.nunique():,} users | '\n"
         "      f'{inter.parent_asin.nunique():,} items')\n"
         "density = len(inter) / (inter.user_id.nunique() * inter.parent_asin.nunique())\n"
         "print(f'density: {density:.5%}')\n"
         "inter.head()"),

    code("fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))\n"
         "inter.user_id.value_counts().clip(upper=50).plot.hist(bins=45, ax=ax[0])\n"
         "ax[0].set(title='Interactions per user (clipped at 50)', xlabel='count')\n"
         "inter.parent_asin.value_counts().clip(upper=150).plot.hist(bins=50, ax=ax[1])\n"
         "ax[1].set(title='Interactions per item (clipped at 150)', xlabel='count')\n"
         "inter.rating.value_counts().sort_index().plot.bar(ax=ax[2])\n"
         "ax[2].set(title='Rating distribution', xlabel='stars')\n"
         "plt.tight_layout()"),

    md("**Observations.**\n"
       "- **Very sparse:** density is ~0.04%. The median user has only 6 interactions "
       "(mean 7.5), so after holding out 2 per user, training has ≈5.5 per user. "
       "Collaborative models have little to learn from per user.\n"
       "- **Long tail of items:** the median item has 15 interactions but the most popular "
       "has 4,616; the top 10% of items account for 37% of all interactions. This is why "
       "popularity is a strong baseline, and why many test items are 'cold'.\n"
       "- **Ratings are mostly positive** (66% five-star, only 10% one- or two-star), so we "
       "treat every rating as a positive interaction instead of predicting stars. "
       "Predicting a 4–5 star rating would be close to trivial; predicting *which* item "
       "is the harder and more useful problem."),

    code("t = pd.to_datetime(inter.timestamp, unit='ms')\n"
         "t.dt.year.value_counts().sort_index().plot.bar(figsize=(8, 3), "
         "title='Interactions per year')"),

    md("Interactions span 2005–2023 but most (≈80%) are from 2017 onward; 2023 is "
       "partial because the dataset was collected during that year. Because we split by "
       "time per user, the test set is skewed toward recent purchases, as it would be in "
       "deployment."),

    code("items.main_category.value_counts().head(10)"),

    md("94% of items are labelled *AMAZON FASHION*; the rest are clothing-adjacent items "
       "that Amazon also files under Clothing, Shoes & Jewelry (costumes, sports apparel, "
       "a few odd ones like children's books). We keep them: they are part of real "
       "browsing behaviour, and removing them would require hand-made rules."),

    code("# A random sample of product images\n"
         "sample = items.sample(12, random_state=SEED)\n"
         "fig, axes = plt.subplots(2, 6, figsize=(14, 5))\n"
         "for ax, (_, r) in zip(axes.ravel(), sample.iterrows()):\n"
         "    ax.imshow(Image.open(f'data/images/{r.parent_asin}.jpg'))\n"
         "    ax.set_title(str(r.title)[:28], fontsize=7)\n"
         "    ax.axis('off')\n"
         "plt.tight_layout()"),

    md("**Image features.** Each item's main product image (studio photo on a white "
       "background, typical for Amazon) was resized to ≤256px and encoded once with "
       "OpenCLIP ViT-B/32 (LAION-2B weights) into a 512-d, L2-normalised vector "
       "(`embed_images.py`). All 19,929 image URLs downloaded successfully; the 5 items "
       "without an image get a zero vector. A quick sanity check below: nearest "
       "neighbours in CLIP space look visually and semantically similar."),

    code("clip_emb = np.load('data/clip_embeddings.npy')\n"
         "clip_asins = open('data/clip_asins.txt').read().split('\\n')\n"
         "row = {a: k for k, a in enumerate(clip_asins)}\n"
         "fig, axes = plt.subplots(3, 5, figsize=(11, 7))\n"
         "for ax_row, q in zip(axes, items.sample(3, random_state=1).parent_asin):\n"
         "    nn = np.argsort(-(clip_emb @ clip_emb[row[q]]))[:5]   # first one is the query itself\n"
         "    for a, j in zip(ax_row, nn):\n"
         "        a.imshow(Image.open(f'data/images/{clip_asins[j]}.jpg')); a.axis('off')\n"
         "    ax_row[0].set_title('query', fontsize=9)\n"
         "plt.suptitle('CLIP nearest neighbours (left: query item)'); plt.tight_layout()"),

    md("## 3. Modeling\n"
       "**Formulation:** input = a user's interaction history (plus, for visual models, "
       "each item's CLIP image embedding); output = a score for every item; "
       "objective = rank items the user will interact with above those they won't.\n\n"
       "The split, evaluation and model code lives in `recsys.py` so it can be read "
       "on its own. Models, from simplest to most complex:\n\n"
       "| Model | Idea | Pros | Cons |\n|---|---|---|---|\n"
       "| Popularity | most-interacted items for everyone | trivial, strong on sparse data | not personalised |\n"
       "| Item-Jaccard | items co-purchased with your history (course: Jaccard similarity) | interpretable, no training | most item pairs never co-occur, so most scores are 0 |\n"
       "| BPR-MF | learn user/item latent factors to rank seen > unseen items | personalised, optimises ranking directly | needs interactions; weak for rarely-bought items |\n"
       "| CLIP visual | rank items by how similar they look to what you bought | works for items with no history | ignores what people actually buy together |"),

    code("import importlib, recsys\nimportlib.reload(recsys)\n"
         "from recsys import Dataset, evaluate, metrics, Random, Popularity, ItemJaccard, VisualKNN, BPR\n\n"
         "data = Dataset(inter, clip_emb, clip_asins)\n"
         "print(f'train: {len(data.train):,} interactions | validation: {data.n_users:,} '\n"
         "      f'| test: {data.n_users:,} (one held-out item per user)')"),

    md("### BPR hyperparameters\n"
       "BPR overfits quickly on this sparse data (≈5.5 interactions per user): with weak "
       "regularisation (λ = 1e-4) validation NDCG peaked at epoch 5 and then fell. "
       "We tuned on the **validation** split only (best epoch chosen by validation NDCG@10):\n\n"
       "| dim | lr | λ (reg) | best epoch | val AUC | val Recall@10 | val NDCG@10 |\n"
       "|---|---|---|---|---|---|---|\n"
       "| 64 | 5e-3 | 1e-4 | 5 | 0.638 | – | 0.0064 |\n"
       "| 64 | 5e-3 | 0.01 | 30 | 0.702 | 0.0239 | 0.0176 |\n"
       "| 64 | 5e-3 | 0.1 | 6 | 0.681 | 0.0223 | 0.0171 |\n"
       "| 64 | 1e-3 | 0.1 | 28 | 0.713 | 0.0251 | 0.0183 |\n"
       "| 128 | 1e-3 | 0.1 | 28 | 0.715 | 0.0247 | 0.0181 |\n"
       "| 64 | 1e-3 | 1.0 | 26 | 0.681 | 0.0218 | 0.0170 |\n"
       "| 64 | 1e-3 | 0.03 | 60 | 0.738 | 0.0262 | 0.0185 |\n"
       "| **64** | **2e-3** | **0.05** | **32** | **0.743** | **0.0264** | **0.0188** |\n\n"
       "Larger dimension didn't help; the final model uses the bold row."),

    code("bpr = BPR(data, epochs=40).fit(eval_every=2)\n"
         "h = pd.DataFrame(bpr.history)\n"
         "fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))\n"
         "ax[0].plot(h.epoch, h.loss); ax[0].set(title='BPR training loss', xlabel='epoch')\n"
         "ax[1].plot(h.epoch, h['NDCG@10']); ax[1].set(title='Validation NDCG@10', xlabel='epoch')\n"
         "plt.tight_layout()"),

    md("### Hybrid models: adding what the item looks like\n"
       "**VBPR** (He & McAuley, 2016) extends BPR-MF with a visual term:\n\n"
       "$$\\text{score}(u,i) = \\beta_i + \\gamma_u^\\top\\gamma_i + "
       "\\theta_u^\\top (E f_i) + \\beta'^\\top f_i$$\n\n"
       "where $f_i$ is the frozen 512-d CLIP embedding of item $i$'s image, $E$ projects it "
       "into a 32-d 'visual style' space, $\\theta_u$ is the user's visual taste and $\\beta'$ "
       "is a global visual bias. $E$ and $\\beta'$ are shared across items, so an item with "
       "almost no purchases still gets a score from its image. "
       "We use CLIP features instead of the CNN features in the original paper, and keep "
       "them frozen (no image-network training), so it runs on a laptop.\n\n"
       "**Blend** is a simpler late-fusion hybrid: standardise BPR and CLIP-similarity "
       "scores per user and mix them, $(1-w)\\cdot\\text{BPR} + w\\cdot\\text{CLIP}$.\n\n"
       "**VBPR tuning (validation).** The key knob is $\\lambda_v$, the extra penalty on "
       "the shared visual weights. *Cold AUC* = AUC on validation items with ≤ 10 training "
       "interactions.\n\n"
       "| model | λ_v | val AUC | val Recall@10 | val NDCG@10 | cold AUC |\n"
       "|---|---|---|---|---|---|\n"
       "| BPR-MF (reference) | – | 0.743 | 0.0264 | 0.0188 | 0.419 |\n"
       "| VBPR | 1.0 | 0.744 | 0.0259 | 0.0188 | 0.418 |\n"
       "| VBPR | 0.1 | 0.741 | 0.0258 | 0.0187 | 0.410 |\n"
       "| **VBPR** | **0.01** | **0.746** | **0.0245** | **0.0167** | **0.488** |\n"
       "| VBPR, warm-started from BPR | 0.01 | 0.747 | 0.0258 | 0.0187 | 0.429 |\n\n"
       "With strong regularisation the visual weights shrink to zero and VBPR *becomes* "
       "BPR. Weakening it lets the image help cold items (+0.07 cold AUC) at a cost of "
       "about 10% NDCG@10. We keep λ_v = 0.01 because it is the only setting where the "
       "visual part makes a real difference; the blend below shows the same tradeoff "
       "more directly."),

    code("from recsys import VBPR, Blend\n"
         "vbpr = VBPR(data, reg_v=0.01, epochs=40).fit(eval_every=2)\n"
         "visual = VisualKNN(data)"),

    code("# Tradeoff: sweep the blend weight on the VALIDATION split\n"
         "val_cold = data.item_train_count[data.val] <= 10\n"
         "sweep = []\n"
         "for w in [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]:\n"
         "    r, n = evaluate(Blend(bpr, visual, w), data, 'val')\n"
         "    sweep.append({'w': w, **metrics(r, n), 'cold AUC': metrics(r[val_cold], n[val_cold])['AUC']})\n"
         "sweep = pd.DataFrame(sweep)\n"
         "fig, ax = plt.subplots(figsize=(6, 4))\n"
         "ax.plot(sweep['cold AUC'], sweep['NDCG@10'], 'o-')\n"
         "for _, r in sweep.iterrows():\n"
         "    ax.annotate(f\"w={r.w:g}\", (r['cold AUC'], r['NDCG@10']), fontsize=8,\n"
         "                xytext=(4, 4), textcoords='offset points')\n"
         "ax.set(xlabel='cold-item AUC (validation)', ylabel='overall NDCG@10 (validation)',\n"
         "       title='Blend weight: top-10 accuracy vs. cold-start quality')\n"
         "sweep.round(4)"),

    md("w = 0 is pure BPR and w = 1 is pure CLIP similarity. A small visual weight "
       "(w = 0.1) keeps almost all of BPR's NDCG@10 while improving AUC; larger weights "
       "steadily improve cold-item ranking but lose top-10 accuracy. Which point is "
       "'best' depends on the goal: a homepage showing 10 items favours small w, while "
       "surfacing new or niche items favours larger w. We report w = 0.1 and w = 0.5 "
       "on test."),

    md("## 4. Evaluation\n"
       "Every model is scored by the same function (`evaluate` in `recsys.py`): for each "
       "user, score all items, remove items already in their history, and find where "
       "the held-out test item ranks."),

    code("models = [Random(data), Popularity(data), ItemJaccard(data), visual, bpr, vbpr,\n"
         "          Blend(bpr, visual, 0.1), Blend(bpr, visual, 0.5)]\n"
         "ranks, results = {}, []\n"
         "for m in models:\n"
         "    r, n = evaluate(m, data, 'test')\n"
         "    ranks[m.name] = (r, n)\n"
         "    results.append({'model': m.name, **metrics(r, n)})\n"
         "results = pd.DataFrame(results).set_index('model')\n"
         "results.style.format('{:.4f}').highlight_max(color='#cfe8cf')"),

    md("### Cold-start vs. warm items\n"
       "Group test cases by how many training interactions the held-out item had. "
       "Collaborative models should struggle on rarely-bought items; this is where "
       "visual features are expected to help."),

    code("cnt = data.item_train_count[data.test]\n"
         "bins = [-1, 5, 10, 25, 50, np.inf]\n"
         "labels = ['0-5', '6-10', '11-25', '26-50', '>50']\n"
         "bucket = pd.cut(cnt, bins, labels=labels)\n"
         "rows = []\n"
         "for name, (r, n) in ranks.items():\n"
         "    for b in labels:\n"
         "        mask = np.asarray(bucket == b)\n"
         "        rows.append({'model': name, 'bucket': b, 'n': mask.sum(), **metrics(r[mask], n[mask])})\n"
         "cold = pd.DataFrame(rows)\n"
         "print('test cases per bucket:', cold.groupby('bucket', observed=True).n.first().to_dict())\n"
         "show = ['Popularity', 'CLIP visual similarity', 'BPR-MF', 'VBPR (BPR + CLIP)',\n"
         "        'Blend BPR + CLIP (w=0.1)', 'Blend BPR + CLIP (w=0.5)']\n"
         "fig, ax = plt.subplots(1, 2, figsize=(13, 4))\n"
         "for metric, a in zip(['AUC', 'NDCG@10'], ax):\n"
         "    cold.pivot(index='bucket', columns='model', values=metric).loc[labels, show].plot.bar(ax=a, rot=0)\n"
         "    a.set(title=f'Test {metric} by item training count', xlabel='training interactions of the test item')\n"
         "    a.legend(fontsize=7)\n"
         "ax[0].axhline(0.5, color='grey', ls='--', lw=0.8)\n"
         "plt.tight_layout()"),

    code("cold.pivot(index='model', columns='bucket', values='AUC')[labels].loc[show].round(3)"),

    md("### Qualitative check\n"
       "For a few test users: their recent purchases, then the top-5 recommendations from "
       "BPR and from the w = 0.5 blend. A green border marks the held-out item."),

    code("blend = Blend(bpr, visual, 0.5)\n"
         "title = items.set_index('parent_asin').title\n"
         "def top_k(model, u, k=5):\n"
         "    s = np.asarray(model.score(np.array([u])), dtype=np.float32)[0]\n"
         "    s[data.X[u].indices] = -np.inf\n"
         "    return np.argsort(-s)[:k]\n\n"
         "def show_user(u):\n"
         "    hist = data.train[data.train.u == u].i.to_numpy()[-5:]\n"
         "    rows = [('history', hist), ('BPR', top_k(bpr, u)), ('Blend w=0.5', top_k(blend, u))]\n"
         "    fig, axes = plt.subplots(3, 5, figsize=(11, 7))\n"
         "    for (label, idx), row in zip(rows, axes):\n"
         "        for a in row: a.axis('off')\n"
         "        for a, i in zip(row, idx):\n"
         "            a.imshow(Image.open(f'data/images/{data.item_ids[i]}.jpg'))\n"
         "            a.set_title(str(title.get(data.item_ids[i], ''))[:22], fontsize=7)\n"
         "            if i == data.test[u]:\n"
         "                for sp_ in a.spines.values(): sp_.set(visible=True, color='green', lw=3)\n"
         "                a.axis('on'); a.set_xticks([]); a.set_yticks([])\n"
         "        row[0].text(-0.15, 0.5, label, transform=row[0].transAxes, rotation=90,\n"
         "                    va='center', ha='right', fontsize=10, weight='bold')\n"
         "    plt.tight_layout()\n\n"
         "for u in rng.choice(data.n_users, 2, replace=False):\n"
         "    show_user(u)"),

    md("### Summary of results\n"
       "- **BPR-MF is the best single model for top-10 accuracy**, but only modestly beats "
       "popularity (NDCG@10 0.0209 vs 0.0193), which is expected for data this sparse.\n"
       "- **Images matter most for the long tail.** For items with ≤ 5 training "
       "interactions, popularity (AUC 0.07) and BPR (0.24) rank the true item *below "
       "random*; CLIP similarity (0.60) is the only model above random, and every hybrid "
       "improves on BPR there (VBPR 0.36, blend w=0.5 0.42).\n"
       "- **There is no free lunch:** more visual weight → better cold-item ranking but "
       "worse top-10 accuracy, because top-10 lists are dominated by popular items where "
       "collaborative signal is strongest. A small visual weight (blend w=0.1) gives the "
       "best AUC (0.732) while keeping almost all of BPR's NDCG@10.\n"
       "- **VBPR did not beat BPR overall.** Strongly regularised, its visual weights shrink "
       "to zero; weakly regularised, it helps cold items but loses some top-10 accuracy.\n\n"
       "**Limitations:** one random user sample and one seed (differences of ~0.001 in "
       "NDCG@10 are within noise); the subset is restricted to the 20k most-rated items, "
       "so truly brand-new items are rare; CLIP features are generic and were not "
       "fine-tuned on fashion."),

    md("## 5. Related work\n"
       "**This dataset.** Amazon review data from the McAuley lab has been released in "
       "several versions: 2014 (McAuley et al., SIGIR 2015; He & McAuley, WWW 2016), "
       "2018 (Ni, Li & McAuley, EMNLP 2019) and the 2023 version used here (Hou et al., "
       "2024, introduced with the BLaIR language model for retrieval and recommendation). "
       "The 2023 release provides official 5-core files and timestamp-based splits as "
       "standard benchmarks, which is why we started from the 5-core ratings.\n\n"
       "**Collaborative baselines.** Item-to-item collaborative filtering (Linden, Smith & "
       "York, 2003) is the classic approach behind Amazon's 'customers who bought this also "
       "bought'; our Jaccard model is the course version. BPR (Rendle et al., UAI 2009) "
       "optimises a pairwise ranking loss whose expectation is the AUC, which is why we "
       "report AUC alongside top-k metrics. Dacrema, Cremonesi & Jannach (RecSys 2019) "
       "showed that well-tuned simple baselines, including popularity and item-kNN, are "
       "often competitive with complex models; our finding that BPR only modestly beats "
       "popularity is in line with that.\n\n"
       "**Visual recommendation.** McAuley et al. (SIGIR 2015) used CNN image features to "
       "model visual compatibility between Amazon products (substitutes and complements). "
       "**VBPR** (He & McAuley, AAAI 2016) added image features to BPR-MF and evaluated on "
       "Amazon clothing and Tradesy, reporting AUC gains over BPR that were largest for "
       "cold-start items. Kang et al. (CVPR 2019, *Complete the Look*) recommend fashion "
       "items that complement a scene photo. CLIP (Radford et al., ICML 2021) learns image "
       "embeddings from image–text pairs; we use the open re-implementation OpenCLIP "
       "trained on LAION-2B.\n\n"
       "**How our results compare.** Like VBPR, we find that visual features help most on "
       "cold items. Unlike the paper, we do not see VBPR beating BPR overall. Likely "
       "reasons: (1) we filtered to the 20k most-rated items, so most test items already "
       "have enough interactions for BPR, leaving less room for images; (2) we use frozen, "
       "general-purpose CLIP features rather than features chosen for this task; "
       "(3) we evaluate with full ranking and top-10 metrics in addition to AUC, and top-10 "
       "metrics reward popular items, where images add little. Our absolute numbers are "
       "not directly comparable to the paper's (different data version, filtering and "
       "split).\n\n"
       "**References**\n"
       "- Rendle, Freudenthaler, Gantner & Schmidt-Thieme. *BPR: Bayesian Personalized Ranking from Implicit Feedback.* UAI 2009.\n"
       "- Linden, Smith & York. *Amazon.com recommendations: item-to-item collaborative filtering.* IEEE Internet Computing, 2003.\n"
       "- McAuley, Targett, Shi & van den Hengel. *Image-based recommendations on styles and substitutes.* SIGIR 2015.\n"
       "- He & McAuley. *VBPR: Visual Bayesian Personalized Ranking from Implicit Feedback.* AAAI 2016.\n"
       "- He & McAuley. *Ups and downs: Modeling the visual evolution of fashion trends with one-class collaborative filtering.* WWW 2016.\n"
       "- Ni, Li & McAuley. *Justifying recommendations using distantly-labeled reviews and fine-grained aspects.* EMNLP 2019.\n"
       "- Kang, Fang, Wang & McAuley. *Complete the Look: Scene-based complementary product recommendation.* CVPR 2019.\n"
       "- Dacrema, Cremonesi & Jannach. *Are we really making much progress? A worrying analysis of recent neural recommendation approaches.* RecSys 2019.\n"
       "- Radford et al. *Learning transferable visual models from natural language supervision* (CLIP). ICML 2021.\n"
       "- Hou, Li, He, Yan, Chen & McAuley. *Bridging language and items for retrieval and recommendation* (BLaIR, Amazon Reviews 2023). arXiv 2024."),

    md("---\n**Reproducing this notebook:** `prepare_data.py` → `download_images.py` → "
       "`embed_images.py` build everything in `data/`; models and evaluation are in "
       "`recsys.py`. Random seeds are fixed (158 for sampling, 0 for training)."),
]

nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                             "language": "python"}
nbf.write(nb, "workbook.ipynb")
print("wrote workbook.ipynb")

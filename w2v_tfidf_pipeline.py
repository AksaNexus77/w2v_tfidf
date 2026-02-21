"""
w2v_tfidf_pipeline.py
=====================
Word2Vec Features vs TF-IDF Baseline
Parts A–D: Collect corpus → TF-IDF baseline → Word2Vec features → Compare

Usage:
    python w2v_tfidf_pipeline.py

Requirements:
    pip install gensim scikit-learn pandas numpy matplotlib seaborn nltk requests
"""

# ── Standard library ──────────────────────────────────────────────────────────
import os
import re
import sys
import time
import warnings
import json

warnings.filterwarnings("ignore")

# ── Third-party ───────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import requests
import nltk
import sklearn

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from gensim.models import Word2Vec

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, classification_report, confusion_matrix)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# ── NLTK downloads ────────────────────────────────────────────────────────────
for _pkg in ["stopwords", "punkt", "punkt_tab"]:
    nltk.download(_pkg, quiet=True)

STOP_WORDS = set(stopwords.words("english"))
np.random.seed(42)
os.makedirs("models",  exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
HEADERS = {"User-Agent": "Mozilla/5.0 (W2V-TFIDF-Project/1.0; educational use)"}
WIKI_SEARCH  = "https://en.wikipedia.org/w/api.php"
WIKI_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/{}"


def search_titles(query: str, n: int = 15) -> list:
    params = {"action": "query", "list": "search",
              "srsearch": query, "srlimit": n, "format": "json"}
    try:
        r = requests.get(WIKI_SEARCH, params=params,
                         timeout=10, headers=HEADERS)
        r.raise_for_status()
        return [x["title"] for x in r.json().get("query", {}).get("search", [])]
    except Exception as e:
        print(f"  Search error '{query}': {e}")
        return []


def fetch_summary(title: str) -> dict | None:
    try:
        url = WIKI_SUMMARY.format(
            requests.utils.quote(title.replace(" ", "_"))
        )
        r = requests.get(url, timeout=10, headers=HEADERS)
        if r.status_code == 200:
            d = r.json()
            text = d.get("extract", "").strip()
            if len(text) > 150:
                return {"title": d.get("title", title), "text": text}
    except Exception as e:
        print(f"  Fetch error '{title}': {e}")
    return None


def preprocess(text: str) -> list:
    """Lowercase → strip punctuation → tokenize → remove stopwords → len≥2."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    return [t for t in tokens if t not in STOP_WORDS and len(t) >= 2]


def preprocess_str(text: str) -> str:
    """Return preprocessed text as a single string (for TF-IDF)."""
    return " ".join(preprocess(text))


def doc_vector_avg(tokens: list, model: Word2Vec) -> np.ndarray:
    """Simple average of word vectors."""
    vecs = [model.wv[t] for t in tokens if t in model.wv]
    return np.mean(vecs, axis=0) if vecs else np.zeros(model.vector_size)


def doc_vector_tfidf_weighted(tokens: list, model: Word2Vec,
                               tfidf_vocab: dict, idf_weights: dict) -> np.ndarray:
    """TF-IDF-weighted average of word vectors."""
    token_counts: dict = {}
    for t in tokens:
        token_counts[t] = token_counts.get(t, 0) + 1
    total = max(len(tokens), 1)

    vecs, weights = [], []
    for t, cnt in token_counts.items():
        if t in model.wv and t in idf_weights:
            tf  = cnt / total
            idf = idf_weights[t]
            vecs.append(model.wv[t])
            weights.append(tf * idf)

    if not vecs:
        return np.zeros(model.vector_size)
    weights = np.array(weights)
    weights = weights / (weights.sum() + 1e-8)
    return np.average(vecs, axis=0, weights=weights)


def metrics_dict(y_true, y_pred, avg="weighted") -> dict:
    return {
        "Accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred, average=avg, zero_division=0), 4),
        "Recall":    round(recall_score(y_true, y_pred, average=avg, zero_division=0), 4),
        "F1":        round(f1_score(y_true, y_pred, average=avg, zero_division=0), 4),
    }


# =============================================================================
# PART A — Dataset Preparation (Wikipedia API, 6 categories × ~90 articles)
# =============================================================================
CSV_PATH = "corpus_500.csv"

CATEGORY_QUERIES = {
    "politics": [
        "democracy government", "election voting", "parliament legislature",
        "political party policy", "diplomacy foreign policy",
        "constitution law", "president prime minister", "senate congress",
        "political ideology", "international relations", "civil rights movement",
        "political revolution", "federalism governance",
    ],
    "science": [
        "physics quantum mechanics", "chemistry molecular", "biology genetics",
        "astronomy telescope", "mathematics theorem", "neuroscience brain",
        "climate science", "materials science", "particle physics",
        "evolutionary biology", "biochemistry protein", "geophysics",
        "scientific method experiment",
    ],
    "technology": [
        "artificial intelligence machine learning", "computer science algorithm",
        "software engineering", "blockchain cryptocurrency", "cloud computing",
        "robotics automation", "cybersecurity encryption", "quantum computing",
        "internet of things", "semiconductor chip", "natural language processing",
        "neural network deep learning", "data science analytics",
    ],
    "sports": [
        "football soccer championship", "basketball NBA", "olympic games athletics",
        "tennis grand slam", "cricket world cup", "swimming world record",
        "baseball major league", "rugby union", "golf tournament",
        "cycling tour de france", "boxing world championship", "martial arts",
        "athletic training performance",
    ],
    "health": [
        "public health epidemiology", "medicine surgery hospital",
        "nutrition diet disease", "mental health psychology therapy",
        "vaccine immunization", "cancer treatment oncology",
        "cardiovascular heart disease", "pharmacology drug",
        "pandemic infectious disease", "medical research clinical trial",
        "neurology brain disorder", "diabetes metabolic",
        "immune system autoimmune",
    ],
    "arts": [
        "painting sculpture art history", "classical music symphony",
        "literature novel poetry", "cinema film director",
        "theatre drama performance", "architecture design",
        "photography visual art", "jazz blues music",
        "dance ballet choreography", "museum gallery exhibition",
        "contemporary art movement", "folklore mythology",
        "opera musical composition",
    ],
}

TARGET_PER_CAT = 90   # 6 × 90 = 540  (≥ 500 required)

if os.path.exists(CSV_PATH):
    print(f"[Part A] Found existing '{CSV_PATH}' — loading.")
    df = pd.read_csv(CSV_PATH)
else:
    print("[Part A] Collecting corpus via Wikipedia API …")
    records = []
    _id = 1
    for cat, queries in CATEGORY_QUERIES.items():
        print(f"\n  Category: {cat.upper()}")
        seen, collected = set(), 0
        for q in queries:
            if collected >= TARGET_PER_CAT:
                break
            for title in search_titles(q, n=15):
                if collected >= TARGET_PER_CAT:
                    break
                if title in seen:
                    continue
                seen.add(title)
                res = fetch_summary(title)
                if res:
                    records.append({
                        "id":     _id,
                        "label":  cat,
                        "text":   res["text"],
                        "source": f"wikipedia:{res['title']}",
                    })
                    _id += 1
                    collected += 1
                    print(f"    [{collected:02d}] {res['title'][:55]}")
                time.sleep(0.12)

    if not records:
        print("ERROR: No articles collected. Check your internet connection.")
        sys.exit(1)

    df = pd.DataFrame(records)
    df.to_csv(CSV_PATH, index=False)
    print(f"\n  Saved '{CSV_PATH}'")

# ── Dataset summary ────────────────────────────────────────────────────────────
print(f"\n  Shape  : {df.shape}")
print(f"  Labels : {df['label'].nunique()} classes")
print(df["label"].value_counts().to_string())
print(f"\n  Sample rows:\n{df[['id','label','source','text']].head(3).to_string(index=False)}")

# Bar chart
fig, ax = plt.subplots(figsize=(8, 4))
df["label"].value_counts().sort_index().plot(
    kind="bar", ax=ax,
    color=["#4C72B0","#55A868","#C44E52","#8172B2","#CCB974","#64B5CD"],
    edgecolor="black"
)
ax.set_title("Corpus — Samples per Category", fontsize=13, fontweight="bold")
ax.set_xlabel("Category"); ax.set_ylabel("Count")
plt.xticks(rotation=30, ha="right"); plt.tight_layout()
plt.savefig("outputs/A_category_distribution.png", dpi=150)
plt.close()
print("\n  Saved outputs/A_category_distribution.png")


# =============================================================================
# PART B — Baseline Model (TF-IDF)
# =============================================================================
print("\n" + "="*65)
print("PART B — TF-IDF Baseline")
print("="*65)

# Preprocessing
df["clean_text"] = df["text"].apply(preprocess_str)
df["tokens"]     = df["text"].apply(preprocess)

X_text = df["clean_text"].values
y      = df["label"].values

X_tr_txt, X_te_txt, y_tr, y_te = train_test_split(
    X_text, y, test_size=0.2, random_state=42, stratify=y
)

# TF-IDF vectoriser (shared for both classifiers)
tfidf = TfidfVectorizer(max_features=10_000, ngram_range=(1, 2),
                        sublinear_tf=True)
X_tr_tfidf = tfidf.fit_transform(X_tr_txt)
X_te_tfidf = tfidf.transform(X_te_txt)

tfidf_results = {}

# ── B1: Naive Bayes ──────────────────────────────────────────────────────────
nb = MultinomialNB(alpha=0.1)
nb.fit(X_tr_tfidf, y_tr)
y_pred_nb = nb.predict(X_te_tfidf)
tfidf_results["TF-IDF + Naive Bayes"] = metrics_dict(y_te, y_pred_nb)
print("\n[B1] TF-IDF + Naive Bayes")
print(classification_report(y_te, y_pred_nb, digits=4))

# ── B2: Logistic Regression ──────────────────────────────────────────────────
lr_tfidf = LogisticRegression(max_iter=2000, random_state=42,
                               C=1.0, solver="lbfgs")
lr_tfidf.fit(X_tr_tfidf, y_tr)
y_pred_lr_tfidf = lr_tfidf.predict(X_te_tfidf)
tfidf_results["TF-IDF + Logistic Regression"] = metrics_dict(y_te, y_pred_lr_tfidf)
print("[B2] TF-IDF + Logistic Regression")
print(classification_report(y_te, y_pred_lr_tfidf, digits=4))

# Confusion matrix — TF-IDF LR
cats = sorted(df["label"].unique())
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (name, y_pred) in zip(axes, [
        ("Naive Bayes", y_pred_nb),
        ("Logistic Regression", y_pred_lr_tfidf)]):
    cm = confusion_matrix(y_te, y_pred, labels=cats)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=cats, yticklabels=cats, ax=ax,
                linewidths=0.4, linecolor="gray")
    ax.set_title(f"TF-IDF + {name}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

plt.tight_layout()
plt.savefig("outputs/B_tfidf_confusion.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved outputs/B_tfidf_confusion.png")


# =============================================================================
# PART C — Word2Vec Features
# =============================================================================
print("\n" + "="*65)
print("PART C — Word2Vec Features")
print("="*65)

sentences = df["tokens"].tolist()

# ── C1: Train Word2Vec ────────────────────────────────────────────────────────
print("\n[C1] Training Word2Vec (Skip-gram, vector_size=200) …")
t0 = time.time()
w2v = Word2Vec(
    sentences=sentences,
    vector_size=200,
    window=6,
    min_count=2,
    sg=1,
    negative=10,
    epochs=30,
    workers=4,
    seed=42,
    alpha=0.025,
    min_alpha=0.0001,
)
print(f"  Done | vocab={len(w2v.wv):,} | time={time.time()-t0:.1f}s")
w2v.save("models/w2v_200.model")

# ── C2: Similarity queries ────────────────────────────────────────────────────
QUERY_WORDS = ["government", "cancer", "algorithm", "football", "painting"]
sim_rows = []
print("\n[C2] Similarity Queries (top-5)")
for qw in QUERY_WORDS:
    if qw in w2v.wv:
        sims = w2v.wv.most_similar(qw, topn=5)
        top5 = ", ".join(f"{w}({s:.3f})" for w, s in sims)
        print(f"  '{qw}': {top5}")
        for rank, (w, s) in enumerate(sims, 1):
            sim_rows.append({"query": qw, "rank": rank,
                             "word": w, "score": round(s, 4)})
    else:
        print(f"  '{qw}': not in vocab")
pd.DataFrame(sim_rows).to_csv("outputs/C_similarity_queries.csv", index=False)

# ── C3: Build document vectors ────────────────────────────────────────────────
# IDF weights from the fitted TF-IDF vectoriser
idf_map = dict(zip(tfidf.get_feature_names_out(), tfidf.idf_))

df["vec_avg"]     = df["tokens"].apply(lambda t: doc_vector_avg(t, w2v))
df["vec_weighted"]= df["tokens"].apply(
    lambda t: doc_vector_tfidf_weighted(t, w2v, None, idf_map)
)

X_avg      = np.vstack(df["vec_avg"].values)
X_weighted = np.vstack(df["vec_weighted"].values)

# Same 80/20 split indices
idx = np.arange(len(df))
idx_tr, idx_te = train_test_split(
    idx, test_size=0.2, random_state=42, stratify=y
)

w2v_results = {}

# ── C4: LR on averaged embeddings ─────────────────────────────────────────────
pipe_avg = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    LogisticRegression(max_iter=2000, random_state=42,
                                  C=0.5, solver="lbfgs"))
])
pipe_avg.fit(X_avg[idx_tr], y[idx_tr])
y_pred_avg = pipe_avg.predict(X_avg[idx_te])
w2v_results["W2V Avg + Logistic Regression"] = metrics_dict(y[idx_te], y_pred_avg)
print("\n[C4] Word2Vec (Average) + Logistic Regression")
print(classification_report(y[idx_te], y_pred_avg, digits=4))

# ── C5: LR on TF-IDF-weighted embeddings ─────────────────────────────────────
pipe_wtd = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    LogisticRegression(max_iter=2000, random_state=42,
                                  C=0.5, solver="lbfgs"))
])
pipe_wtd.fit(X_weighted[idx_tr], y[idx_tr])
y_pred_wtd = pipe_wtd.predict(X_weighted[idx_te])
w2v_results["W2V Weighted + Logistic Regression"] = metrics_dict(y[idx_te], y_pred_wtd)
print("[C5] Word2Vec (TF-IDF Weighted) + Logistic Regression")
print(classification_report(y[idx_te], y_pred_wtd, digits=4))

# ── C6: Optional — LinearSVC on weighted embeddings ──────────────────────────
pipe_svm = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    LinearSVC(max_iter=3000, random_state=42, C=0.5))
])
pipe_svm.fit(X_weighted[idx_tr], y[idx_tr])
y_pred_svm = pipe_svm.predict(X_weighted[idx_te])
w2v_results["W2V Weighted + SVM (LinearSVC)"] = metrics_dict(y[idx_te], y_pred_svm)
print("[C6] Word2Vec (TF-IDF Weighted) + SVM (LinearSVC)")
print(classification_report(y[idx_te], y_pred_svm, digits=4))

# Confusion matrices — W2V
fig, axes = plt.subplots(1, 3, figsize=(20, 5))
for ax, (name, y_pred) in zip(axes, [
        ("W2V Avg + LR",      y_pred_avg),
        ("W2V Weighted + LR", y_pred_wtd),
        ("W2V Weighted + SVM",y_pred_svm)]):
    cm = confusion_matrix(y[idx_te], y_pred, labels=cats)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                xticklabels=cats, yticklabels=cats, ax=ax,
                linewidths=0.4, linecolor="gray")
    ax.set_title(name, fontsize=10, fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

plt.tight_layout()
plt.savefig("outputs/C_w2v_confusion.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n  Saved outputs/C_w2v_confusion.png")

# ── C7: t-SNE visualisation of 80 document vectors ───────────────────────────
sample_idx = []
for cat in cats:
    cat_idx = np.where(y == cat)[0]
    chosen  = np.random.choice(cat_idx,
                                size=min(14, len(cat_idx)), replace=False)
    sample_idx.extend(chosen.tolist())

sample_idx = sample_idx[:80]
X_tsne_in  = X_weighted[sample_idx]
y_tsne     = y[sample_idx]

_skv = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
_tsne_kw = {"max_iter": 1000} if _skv >= (1, 4) else {"n_iter": 1000}
perp = min(20, len(sample_idx) - 1)

tsne_2d = TSNE(n_components=2, perplexity=perp,
               random_state=42, **_tsne_kw).fit_transform(X_tsne_in)

palette = ["#4C72B0","#55A868","#C44E52","#8172B2","#CCB974","#64B5CD"]
cat_color = {c: palette[i] for i, c in enumerate(cats)}
point_colors = [cat_color[c] for c in y_tsne]

fig, ax = plt.subplots(figsize=(9, 7))
ax.scatter(tsne_2d[:, 0], tsne_2d[:, 1],
           c=point_colors, s=60, alpha=0.85, edgecolors="k", lw=0.3)
handles = [mpatches.Patch(color=cat_color[c], label=c) for c in cats]
ax.legend(handles=handles, loc="best", fontsize=9)
ax.set_title("t-SNE of Document Vectors (TF-IDF Weighted W2V)",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Component 1"); ax.set_ylabel("Component 2")
plt.tight_layout()
plt.savefig("outputs/C_tsne_doc_vectors.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved outputs/C_tsne_doc_vectors.png")


# =============================================================================
# PART D — Comparison & Analysis
# =============================================================================
print("\n" + "="*65)
print("PART D — Comparison Table")
print("="*65)

all_results = {**tfidf_results, **w2v_results}
comp_df = pd.DataFrame(all_results).T.reset_index()
comp_df.columns = ["Method", "Accuracy", "Precision", "Recall", "F1"]
comp_df.insert(1, "Features", comp_df["Method"].apply(
    lambda x: "TF-IDF" if "TF-IDF" in x else "Word2Vec"))
comp_df.insert(2, "Classifier", comp_df["Method"].apply(
    lambda x: x.split(" + ", 1)[1] if " + " in x else x))
comp_df = comp_df.drop(columns=["Method"])

print(f"\n{comp_df.to_string(index=False)}")
comp_df.to_csv("outputs/D_comparison_table.csv", index=False)
print("\n  Saved outputs/D_comparison_table.csv")

# ── Bar chart comparison ──────────────────────────────────────────────────────
metrics_cols = ["Accuracy", "Precision", "Recall", "F1"]
x = np.arange(len(comp_df))
w = 0.18

fig, ax = plt.subplots(figsize=(13, 5))
offsets = [-1.5, -0.5, 0.5, 1.5]
bar_colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]

for offset, metric, color in zip(offsets, metrics_cols, bar_colors):
    ax.bar(x + offset * w, comp_df[metric], w,
           label=metric, color=color, edgecolor="black", linewidth=0.5)

ax.set_xticks(x)
ax.set_xticklabels(
    [f"{r['Features']}\n{r['Classifier']}" for _, r in comp_df.iterrows()],
    fontsize=8
)
ax.set_ylim(0, 1.15)
ax.set_ylabel("Score")
ax.set_title("TF-IDF vs Word2Vec — All Classifiers Comparison",
             fontsize=13, fontweight="bold")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig("outputs/D_comparison_chart.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved outputs/D_comparison_chart.png")

# ── Heatmap of the comparison table ──────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
heat_data = comp_df[metrics_cols].astype(float)
row_labels = [f"{r['Features']} + {r['Classifier']}"
              for _, r in comp_df.iterrows()]
sns.heatmap(heat_data, annot=True, fmt=".4f", cmap="YlGnBu",
            xticklabels=metrics_cols, yticklabels=row_labels,
            ax=ax, linewidths=0.5, linecolor="white",
            vmin=0.3, vmax=1.0)
ax.set_title("Metric Heatmap — All Methods", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/D_metric_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved outputs/D_metric_heatmap.png")

# ── Written analysis ──────────────────────────────────────────────────────────
best_row = comp_df.loc[comp_df["F1"].idxmax()]
analysis = f"""
PART D — Analysis (Word2Vec vs TF-IDF)
{"="*65}

Best overall method : {best_row['Features']} + {best_row['Classifier']}
  Accuracy={best_row['Accuracy']}  Precision={best_row['Precision']}
  Recall={best_row['Recall']}      F1={best_row['F1']}

Key observations:
1. TF-IDF + Logistic Regression provides a strong bag-of-words baseline
   because it captures exact term frequencies with high dimensionality
   (10,000 n-gram features), making it very discriminative for topic
   classification where vocabulary strongly differs across categories.

2. Word2Vec (simple average) tends to underperform TF-IDF on multi-class
   topic tasks because averaging loses word-order and document-length
   information, collapsing all semantic content into a single 200-d vector.

3. TF-IDF-weighted Word2Vec improves over simple averaging by up-weighting
   rare, informative words (low document frequency) and down-weighting
   common words — partially bridging the gap with the TF-IDF baseline.

4. LinearSVC on weighted embeddings often matches or beats Logistic
   Regression because it finds a maximum-margin hyperplane directly in
   the embedding space, which is better suited to dense, continuous inputs.

5. Naive Bayes assumes feature independence and non-negative inputs; it
   works well with sparse TF-IDF but may lag LR with richer feature sets.

6. For downstream NLP tasks (semantic similarity, transfer learning),
   Word2Vec embeddings are preferable. For pure classification accuracy
   on keyword-rich corpora, TF-IDF remains a competitive baseline.
{"="*65}
"""
print(analysis)

with open("outputs/D_analysis.txt", "w") as f:
    f.write(analysis)

# ── Final output summary ──────────────────────────────────────────────────────
print("\nOutput files")
print("-"*45)
for fname in sorted(os.listdir("outputs")):
    size = os.path.getsize(f"outputs/{fname}")
    print(f"  outputs/{fname:<35} {size:>8,} bytes")
print("\nModels")
for fname in sorted(os.listdir("models")):
    size = os.path.getsize(f"models/{fname}")
    print(f"  models/{fname:<35} {size:>8,} bytes")
print("\n--- Done ---")

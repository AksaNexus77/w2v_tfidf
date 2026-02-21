# Word2Vec Features vs TF-IDF Baseline

End-to-end NLP comparison project: Wikipedia API corpus → TF-IDF classifiers → Word2Vec classifiers → comparison table.

## Project Structure

```
w2v_tfidf/
├── W2V_vs_TFIDF.ipynb          ← main notebook (Parts A–D)
├── w2v_tfidf_pipeline.py       ← standalone script version
├── requirements.txt
├── README.md
├── corpus_500.csv              ← generated after first run (≥ 500 samples)
├── models/
│   └── w2v_200.model           ← saved Word2Vec model
└── outputs/
    ├── A_category_distribution.png
    ├── B_tfidf_confusion.png
    ├── C_w2v_confusion.png
    ├── C_tsne_doc_vectors.png
    ├── C_similarity_queries.csv
    ├── D_comparison_table.csv
    ├── D_comparison_chart.png
    ├── D_metric_heatmap.png
    └── D_analysis.txt
```

## Quick Start

```bash
git clone https://github.com/<your-username>/w2v-tfidf-comparison.git
cd w2v-tfidf-comparison
pip install -r requirements.txt

# Option 1 — Jupyter notebook
jupyter notebook W2V_vs_TFIDF.ipynb

# Option 2 — standalone script
python w2v_tfidf_pipeline.py
```

The first run hits the Wikipedia API and saves `corpus_500.csv`. Subsequent runs load the CSV directly (no re-scraping).

## Dataset

| Property | Value |
|----------|-------|
| Source | Wikipedia REST API |
| Categories | politics, science, technology, sports, health, arts |
| Target size | 6 × 90 = 540 samples |
| CSV columns | id, label, text, source |

## Models & Features

| # | Features | Classifier |
|---|----------|------------|
| B1 | TF-IDF (10k n-grams) | Naive Bayes |
| B2 | TF-IDF (10k n-grams) | Logistic Regression |
| C4 | W2V avg (200d) | Logistic Regression |
| C5 | W2V TF-IDF weighted (200d) | Logistic Regression |
| C6 | W2V TF-IDF weighted (200d) | LinearSVC |

## Comparison Table (fill in after running)

| Features | Classifier | Accuracy | Precision | Recall | F1 |
|----------|------------|----------|-----------|--------|----|
| TF-IDF | Naive Bayes | | | | |
| TF-IDF | Logistic Regression | | | | |
| W2V Avg | Logistic Regression | | | | |
| W2V Weighted | Logistic Regression | | | | |
| W2V Weighted | SVM (LinearSVC) | | | | |

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `Search error: Expecting value` | Add `User-Agent` header — already fixed |
| `KeyError: 'category'` | API returned 0 results; check internet connection |
| `TSNE n_iter error` | Handled automatically via version check |
| `multi_class error` | Removed — `lbfgs` handles multiclass natively |
| Low W2V accuracy | Increase `TARGET_PER_CAT` from 90 to 150+ |

## License

MIT — free to use for academic purposes.

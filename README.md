# Web Browser Analytics — Decoding Mobile Engagement

> End-to-end ML project analysing 10,000 mobile browsing sessions:  
> device-type prediction · user lifecycle analysis · audience segmentation · recommendation system

---

## Project Overview

This project explores internet browsing data from a prominent mobile browser to uncover
patterns in consumer behaviour. Four ML-driven research avenues are pursued:

| # | Task | Technique |
|---|------|-----------|
| 1 | **Device Type Prediction** | Multi-class classification (Random Forest, XGBoost, Logistic Regression) |
| 2 | **User Lifecycle & Consumption** | RFM analysis, retention curves, cohort analysis |
| 3 | **Audience Segmentation** | K-Means clustering with elbow + silhouette selection |
| 4 | **Domain Recommendations** | Popularity baseline + Item-Based Collaborative Filtering |

---

## Repository Structure

```
BrowserAnalytics/
├── data/
│   └── web_usage.csv            # Raw dataset (10,000 sessions)
├── notebooks/
│   ├── 01_EDA_and_Data_Cleaning.ipynb
│   ├── 02_Device_Type_Prediction.ipynb
│   ├── 03_User_Lifecycle_Analysis.ipynb
│   ├── 04_Audience_Segmentation.ipynb
│   └── 05_Recommendation_System.ipynb
├── src/
│   ├── data_loader.py           # CSV loading & date parsing
│   ├── preprocessing.py         # Feature engineering & encoding
│   ├── features.py              # Task-specific feature builders
│   ├── visualization.py         # Reusable plotting helpers
│   └── models/
│       ├── device_classifier.py # Classification pipeline
│       ├── clustering.py        # K-Means segmentation
│       └── recommender.py       # Popularity & item-based CF
├── tests/
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   └── test_features.py
├── reports/
│   └── figures/                 # Auto-generated plots
├── models/
│   └── saved/                   # Persisted model artefacts (.pkl)
├── requirements.txt
├── setup.py
└── setup_venv.sh
```

---

## Quick Start

### 1. Set Up the Environment

```bash
# Clone the repository
git clone https://github.com/maheshgadi-ai/browser-analytics.git
cd browser-analytics

# Create venv and install all dependencies (one command)
bash setup_venv.sh

# Activate the environment
source venv/bin/activate
```

### 2. Run Unit Tests

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

Tests cover data loading, preprocessing, and feature building across **54 test cases**.

| Test File | What It Covers |
|-----------|----------------|
| `tests/test_data_loader.py` | CSV loading, byte-string stripping, date parsing |
| `tests/test_preprocessing.py` | Device labeling, screen features, encoding, scaling |
| `tests/test_features.py` | RFM builder, interaction matrix, top-domain ranking |

### 3. Train & Evaluate Models (Notebooks)

```bash
jupyter notebook notebooks/
```

Open notebooks in order: `01` → `02` → `03` → `04` → `05`.

### 4. Train from the Terminal (no Jupyter)

```bash
python - <<'EOF'
import sys; sys.path.insert(0, 'src')
from data_loader import load_clean
from preprocessing import add_device_label, add_screen_features, encode_categoricals
from features import build_device_features
from models.device_classifier import train_and_evaluate

df = load_clean('data/web_usage.csv')
df = add_device_label(df)
df = add_screen_features(df)
df_enc, _ = encode_categoricals(df, ['DomainCategory', 'Country'])
X, y = build_device_features(df_enc)
results = train_and_evaluate(X, y, cv_folds=5)
EOF
```

### 5. Use Pre-Trained Models (No Retraining Needed)

`device_classifier.pkl` and `kmeans_segmentation.pkl` are committed to the repo — use them directly after cloning:

```python
import sys; sys.path.insert(0, 'src')
from models.device_classifier import load_model, predict

# XGBoost model — 97.6% macro F1
artefact = load_model()          # loads models/saved/device_classifier.pkl
predictions = predict(X_new, artefact)
print(predictions)               # ['Android', 'iOS', 'Other', ...]
```

```python
from models.clustering import assign_segments

# K-Means (K=2) segmentation
user_df_with_segments = assign_segments(user_df, feature_cols)
print(user_df_with_segments['Segment'].value_counts())
```

> The recommender model (`item_based_recommender.pkl`, 51 MB) is not tracked in git.  
> Regenerate it by running notebook 05 once.

### 6. Run All Notebooks Headlessly

```bash
pip install nbconvert
for nb in notebooks/0*.ipynb; do
  jupyter nbconvert --to notebook --execute "$nb" --inplace
done
```

Trained models are saved to `models/saved/` and all plots to `reports/figures/`.

---

## Dataset

| Column | Description |
|--------|-------------|
| `Hashed_ui` | Anonymised user identifier |
| `Country` | User's city/region |
| `Carriername` | Mobile carrier |
| `Domain` | Website domain visited |
| `TimeStamp` | Session date (YYYYMMDD) |
| `Device` | Device model string |
| `Screen_width` / `Screen_Height` | Screen resolution in pixels |
| `DomainCategory` | Category of visited domain |
| `Installation_day` | App install date (YYYYMMDD) |
| `Pageviews` | Pages viewed in session |

> **Note:** Raw data contains Python 2 byte-string literals (e.g., `b'Android_VM670'`).  
> `data_loader.py` strips these automatically.

---

## ML Tasks & Results

### Task 1 — Device Type Prediction

**Target:** `DeviceType` ∈ {Android, iOS, Other}  
**Pipeline:** `SimpleImputer → StandardScaler → Classifier`  
**Selection:** 5-fold stratified CV, macro F1-score

**Features used:**
- `Screen_width`, `Screen_Height`, `screen_area`, `screen_aspect`
- `Pageviews`, `days_since_install`, `session_dow`
- `DomainCategory` (label-encoded), `Country` (label-encoded)

**Cross-validation results:**

| Model | CV Macro F1 | ± Std |
|-------|-------------|-------|
| Logistic Regression | 0.4519 | ±0.0063 |
| Random Forest | 0.9734 | ±0.0054 |
| **XGBoost** ✓ | **0.9762** | **±0.0034** |

**XGBoost wins** — hold-out test classification report:

```
              precision    recall  f1-score   support
     Android       0.99      1.00      1.00      4605
       Other       1.00      0.99      0.99      2345
         iOS       1.00      1.00      1.00      1050
    accuracy                           1.00      8000
   macro avg       1.00      1.00      1.00      8000
```

> Saved model: `models/saved/device_classifier.pkl` (tracked in git, no retraining needed)

---

### Task 2 — User Lifecycle Analysis

Key analyses:
- **Retention curve:** % users still active at each tenure week
- **RFM analysis:** Recency · Frequency · Monetary value per user
- **High/low volume segmentation:** Users ±1 std from mean pageviews
- **Day-of-week patterns:** Domain category shifts Mon–Sun

---

### Task 3 — Audience Segmentation

**Algorithm:** K-Means  
**K selection:** Elbow curve (inertia) + silhouette score  
**Features:** total_sessions, total_pageviews, avg_pageviews, unique_domains, unique_categories, avg_days_since_install, avg_screen_area

**Silhouette analysis (K=2 to 10):**

| K | Inertia | Silhouette |
|---|---------|------------|
| **2** ✓ | 14,935 | **0.5113** |
| 3 | 13,213 | 0.4218 |
| 5 | 8,584 | 0.4378 |
| 7 | 6,084 | 0.4910 |

**Optimal K = 2** (highest silhouette score)

| Segment | Size | Profile |
|---------|------|---------|
| 0 | 2,492 | Casual browsers — low sessions, low domain diversity |
| 1 | 348 | Power users — 1.9× more sessions, 2× more unique domains |

> Saved model: `models/saved/kmeans_segmentation.pkl` (tracked in git, no retraining needed)

---

### Task 4 — Recommendation System

| Model | Method | Strengths |
|-------|--------|-----------|
| Popularity Baseline | Global domain popularity filtered by category | Fast, no cold-start |
| Item-Based CF | Cosine similarity on user–domain interaction matrix | Personalised |

**Evaluation:** Precision@10 · Recall@10 · MAP@10

> **Note:** `item_based_recommender.pkl` is excluded from git (51 MB).  
> Run notebook 05 once after cloning to regenerate it: `jupyter nbconvert --to notebook --execute notebooks/05_Recommendation_System.ipynb --inplace`

---

## Key Findings

- **XGBoost dominates** device-type classification with 97.6% macro F1 vs 45% for Logistic Regression — screen dimensions are by far the strongest signal
- **Android dominates** the device mix; iOS users have larger, higher-res screens
- **Social Networking** is the top domain category across all devices
- **User retention** drops sharply in the first 8 weeks post-install
- **Power users (Segment 1)** are a small group (~12% of users) but visit 2× more unique domains and generate disproportionate engagement
- **Weekend browsing** shifts toward Entertainment & Social categories

---

## Tech Stack

| Library | Purpose |
|---------|---------|
| `pandas` / `numpy` | Data manipulation |
| `scikit-learn` | ML pipelines, preprocessing, clustering |
| `xgboost` | Gradient boosted classifier |
| `matplotlib` / `seaborn` | Visualisation |
| `scipy` | Sparse matrices |
| `joblib` | Model persistence |
| `pytest` | Unit testing |
| `jupyter` | Interactive notebooks |

---

## Author

**Mahesh Gadi**  
GitHub: [@maheshgadi-ai](https://github.com/maheshgadi-ai)

---

*Built as an end-to-end ML project demonstrating data engineering, feature extraction,
supervised learning, unsupervised learning, and recommendation systems on real-world browsing data.*

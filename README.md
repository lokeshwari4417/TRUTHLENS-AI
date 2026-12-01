# TruthLens AI – Intelligent Fake News Detection System

> **Know What You Read. Question What You Share.**  
> An end-to-end academic final-year machine learning and natural language processing web application built with Python, Flask, Scikit-learn, TF-IDF, Logistic Regression, Chart.js, and LocalStorage.

---

## 1. Project Overview

**TruthLens AI** is an intelligent news text classification platform that analyzes submitted headlines and news articles to estimate whether the text stylistically resembles **REAL NEWS** or **FAKE NEWS**. It combines a trained TF-IDF + Logistic Regression pipeline with surface text statistics, suspicious linguistic indicator detection, local browser history, dynamic Chart.js analytics, and exportable analysis reports.

> **Important Disclaimer:** TruthLens AI is a machine-learning-based statistical text classification system, **not** a real-time fact-checking engine. Model confidence indicates lexical and stylistic similarity to patterns learned from the training dataset and must never be treated as proof of objective truth or falsehood.

---

## 2. Problem Statement

The rapid circulation of fabricated, clickbait, and emotionally manipulative news across digital platforms makes manual credibility screening difficult at scale. General readers rarely have accessible, transparent tools that highlight both statistical classification confidence and specific linguistic warning signs before sharing articles.

---

## 3. Objectives

- Implement a reproducible NLP preprocessing pipeline (Unicode normalization, URL masking, wire-tag removal, and negation-preserving stopword filtering).
- Train and evaluate a Logistic Regression classifier over TF-IDF unigrams and bigrams using a publicly available fake news dataset.
- Expose clean, validated REST API endpoints via Flask without external databases or paid APIs.
- Provide an intuitive, light-themed SaaS analytics dashboard with real-time prediction confidence, low-confidence handling, and suspicious language indicators.
- Persist user analysis history strictly in browser `localStorage` with search, filtering, sorting, and TXT/JSON/Print report export.

---

## 4. Features

- **News Analysis Workspace**: Headline + article submission with live character/word counters, minimum/maximum validation, loading feedback, and error handling.
- **ML Fake News Prediction**: Live `REAL NEWS` / `FAKE NEWS` classification, calibrated probability split, low-confidence (< 62%) neutral amber alerts, processing time, and top influential n-grams from actual model weights.
- **Text Statistics**: Total words, total characters, sentence count, average sentence length, uppercase word count, exclamation/question mark counts, URL count, and suspicious indicator count.
- **Suspicious Language Pattern Detection**: Audits sensational wording, manipulative urgency, unusual capitalization, excessive punctuation, and unsupported strong claims—with clear explanations that indicators are stylistic cues only.
- **Interactive Dashboard**: Dynamic Chart.js prediction distribution doughnut chart, stacked daily activity bar chart, KPI cards with count-up animations, recent activity feed, and model summary.
- **LocalStorage Analysis History**: Persistent local history with keyword search, class/confidence filters, newest/oldest sorting, detail modal inspection, single-record deletion, and confirmed bulk clear.
- **Educational Sample News**: Curated real, fake, and sensational examples tested live against the trained model.
- **Model Insights Page**: Actual training/testing record counts, accuracy, precision, recall, F1-score, confusion matrix, per-class Chart.js bar chart, top weighted features, and plain-language explanations of TF-IDF and Logistic Regression.
- **Exportable Reports**: Download TXT, download JSON, or print a clean formatted report directly from any analysis or history record.

---

## 5. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript (ES6+), Chart.js 4, Lucide Icons |
| **Backend** | Python 3.11+, Flask 3.1, Werkzeug |
| **Machine Learning** | Scikit-learn (TF-IDF Vectorizer, Logistic Regression) |
| **NLP & Data** | NLTK (stopwords with fallback), Pandas, NumPy, Regex |
| **Persistence** | Joblib (model & vectorizer), Browser `localStorage` (history) |
| **Testing** | Pytest |

No external database, paid API, or cloud subscription is required.

---

## 6. Architecture

```text
+-------------------------------------------------------------------+
|                   Frontend (HTML5 / CSS3 / JS)                    |
|  Overview | Analyze | History (LocalStorage) | Samples | Insights |
+---------------------------------+---------------------------------+
                                  | HTTP + JSON
                                  v
+-------------------------------------------------------------------+
|                      Flask REST API (app.py)                      |
|  GET /  | POST /api/analyze | GET /api/model-info | GET /api/health|
+----------------+---------------------------------+----------------+
                 |                                 |
                 v                                 v
+--------------------------------+   +------------------------------+
|     ML Pipeline (ml/)          |   |   Utilities (utils/)         |
|  preprocess.py -> predict.py   |   |  text_analyzer.py            |
|  model.joblib & vectorizer     |   |  statistics.py               |
+--------------------------------+   +------------------------------+
```

---

## 7. Folder Structure

```text
truthlens-ai/
│
├── app.py                      # Flask application & REST API routes
├── config.py                   # Centralized paths, limits, and hyperparameters
├── requirements.txt            # Python dependencies
├── README.md                   # Complete project documentation
├── .gitignore
│
├── ml/
│   ├── __init__.py
│   ├── download_dataset.py     # Public ISOT dataset downloader
│   ├── preprocess.py           # Text cleaning, normalization, and dataset loading
│   ├── train_model.py          # TF-IDF + Logistic Regression training script
│   ├── evaluate.py             # Accuracy, precision, recall, F1, confusion matrix
│   ├── predict.py              # Input validation, inference, and influence weights
│   └── model/
│       ├── model.joblib        # Saved Logistic Regression model
│       ├── vectorizer.joblib   # Saved TF-IDF Vectorizer
│       └── metrics.json        # Actual evaluation metrics & metadata
│
├── dataset/
│   ├── README.md               # Dataset format & attribution guide
│   ├── True.csv                # ISOT real news (downloaded via script)
│   └── Fake.csv                # ISOT fake news (downloaded via script)
│
├── utils/
│   ├── __init__.py
│   ├── text_analyzer.py        # Suspicious linguistic indicator auditing
│   └── statistics.py           # Word, sentence, punctuation, and URL metrics
│
├── templates/
│   └── index.html              # Single-page SaaS application template
│
├── static/
│   ├── css/
│   │   └── style.css           # Light-theme SaaS design system & print styles
│   └── js/
│       ├── app.js              # SPA controller, API client, and report exports
│       ├── charts.js           # Dynamic Chart.js rendering
│       └── history.js          # Browser LocalStorage history management
│
└── tests/
    ├── test_app.py             # Flask endpoint & error handling tests
    ├── test_model.py           # ML model loading, prediction & edge-case tests
    └── test_preprocessing.py   # NLP cleaning, statistics & indicator tests
```

---

## 8. Dataset Information & Source

TruthLens AI uses the **ISOT Fake News Dataset**, compiled by the University of Victoria Information Security and Object Technology (ISOT) Research Lab:

- **Official Source**: https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/
- **Kaggle Mirror**: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
- **Files**: `dataset/True.csv` and `dataset/Fake.csv` containing `title`, `text`, `subject`, and `date` columns.
- **Preprocessing Note**: To prevent trivial source-tag leakage, leading wire-service datelines (such as `WASHINGTON (Reuters) -`) and the wire tag `reuters` are stripped during preprocessing, and duplicate cleaned articles are removed prior to stratified splitting.

---

## 9. Installation & Running (Windows)

### Step 1: Create and Activate Virtual Environment

```powershell
python -m venv venv
venv\Scripts\activate
```

### Step 2: Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 3: Download & Prepare the Dataset

```powershell
python ml/download_dataset.py
```

*(If offline, download `True.csv` and `Fake.csv` manually from the ISOT links above and place them inside the `dataset/` folder.)*

### Step 4: Train and Evaluate the ML Model

```powershell
python ml/train_model.py
```

This generates `ml/model/model.joblib`, `ml/model/vectorizer.joblib`, and `ml/model/metrics.json`.

### Step 5: Run the Application

```powershell
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

### Step 6: Run Automated Tests

```powershell
pytest -v
```

---

## 10. API Documentation

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the TruthLens AI web interface. |
| `GET` | `/api/health` | Returns server status and whether trained model artifacts are loaded. |
| `GET` | `/api/model-info` | Returns model architecture, dataset details, and actual evaluation metrics. |
| `GET` | `/api/statistics` | Returns validation limits and model summary metrics. |
| `POST` | `/api/analyze` | Accepts JSON `{"headline": "...", "text": "..."}` and returns ML classification, probabilities, confidence, text statistics, and linguistic indicators. |

---

## 11. Model Evaluation Metrics

Actual results evaluated on the held-out 20% stratified test split of the deduplicated ISOT Fake News Dataset (**39,066 total unique records**: **31,252 training** / **7,814 testing**):

| Metric | Score |
| :--- | :--- |
| **Accuracy** | **98.95%** (`0.9895`) |
| **Precision (Weighted)** | **98.95%** (`0.9895`) |
| **Recall (Weighted)** | **98.95%** (`0.9895`) |
| **F1-Score (Weighted)** | **98.95%** (`0.9895`) |

Per-class breakdown:
- **FAKE NEWS** (3,580 test samples): Precision `0.9941`, Recall `0.9830`, F1-Score `0.9885`
- **REAL NEWS** (4,234 test samples): Precision `0.9857`, Recall `0.9950`, F1-Score `0.9904`
- **Confusion Matrix**: `True Fake = 3,519`, `False Real = 61`, `False Fake = 21`, `True Real = 4,213`

---

## 12. Screenshots

> Run `python app.py` and visit `http://127.0.0.1:5000` to capture live screenshots for your academic submission:

- `[Placeholder: Overview Dashboard with KPI Cards and Chart.js Visualizations]`
- `[Placeholder: Analyze News Interface showing Prediction Confidence & Linguistic Indicators]`
- `[Placeholder: Analysis History & LocalStorage Search/Filter View]`
- `[Placeholder: Model Insights Confusion Matrix & Per-Class Performance]`

---

## 13. Limitations & Future Enhancements

**Limitations:**
- Performs statistical pattern classification based on historical training corpora; it cannot fact-check breaking real-world events.
- Domain shift, satire, or short standalone headlines may result in lower confidence predictions.
- Trained on English-language news articles.

**Future Enhancements:**
- Fine-tuned transformer models (DistilBERT / RoBERTa) for deeper contextual semantics.
- Multilingual text classification support.
- Batch CSV upload screening and PDF export generation.

---

## 14. License & Attribution

- Developed for academic and educational research purposes.
- Dataset credit: **ISOT Fake News Dataset**, University of Victoria (Ahmed, H., Traore, I., & Saad, S., *Detecting Opinion Spams and Fake News Using Text Classification*, Security and Privacy, 2018).

# AI Disaster Response System

> **NLP-powered real-time disaster tweet classification with a Flask web interface**

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-2.x-black?logo=flask)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn)](https://scikit-learn.org/)
[![SQLite](https://img.shields.io/badge/SQLite-database-lightblue?logo=sqlite)](https://sqlite.org/)

---

## Overview

When disasters strike, thousands of messages flood social media simultaneously. Emergency response organisations face the challenge of identifying which messages are relevant and which specific category of help is needed — all in real time.

This project builds an end-to-end **machine learning system** that:

1. Ingests raw disaster message data through an **ETL pipeline** and stores it in a SQLite database
2. Trains a **multi-label text classifier** (36 emergency response categories) using NLP feature engineering and a Random Forest ensemble
3. Deploys the trained model as a **Flask web application** where responders can type a message and instantly see which categories it belongs to

![Disaster Response Web App](disaster_response_webpage.PNG)

---

## Project Structure

```
ai-disaster-response/
│
├── app/
│   ├── run.py                  # Flask server entry point
│   └── templates/
│       ├── master.html         # Main landing page with dataset visualisations
│       └── go.html             # Classification results page
│
├── data/
│   ├── disaster_messages.csv   # Raw message dataset (~26k messages)
│   ├── disaster_categories.csv # Category label dataset
│   ├── process_data.py         # ETL pipeline: clean, merge, load to SQLite
│   └── DisasterResponse.db     # Processed SQLite database (generated)
│
├── models/
│   ├── train_classifier.py     # ML pipeline: TF-IDF → MultiOutput RF classifier
│   └── classifier.pkl          # Trained model artefact (generated)
│
├── notebooks/
│   ├── ETL Pipeline Preparation.ipynb   # EDA and ETL prototyping
│   └── ML Pipeline Preparation.ipynb    # Model selection and evaluation
│
├── disaster_response.PNG           # Dataset distribution screenshot
└── disaster_response_webpage.PNG   # Web app screenshot
```

---

## Quickstart

### 1. Clone and install dependencies

```bash
git clone https://github.com/devcode-X/AIDISASTERMANAGEMENT.git
cd AIDISASTERMANAGEMENT
pip install flask pandas scikit-learn sqlalchemy nltk plotly
```

### 2. Run the ETL pipeline

Cleans the raw CSV data, merges messages with categories, and writes to SQLite:

```bash
python data/process_data.py \
    data/disaster_messages.csv \
    data/disaster_categories.csv \
    data/DisasterResponse.db
```

### 3. Train the ML model

Builds a TF-IDF + MultiOutputClassifier pipeline and serialises it to disk:

```bash
python models/train_classifier.py \
    data/DisasterResponse.db \
    models/classifier.pkl
```

### 4. Launch the web app

```bash
python app/run.py
```

Open `http://localhost:3001` in your browser. Type any disaster-related message and the system will classify it across all 36 response categories.

---

## How It Works

### ETL Pipeline (`data/process_data.py`)

| Step | Details |
|---|---|
| **Load** | Read `disaster_messages.csv` and `disaster_categories.csv` |
| **Merge** | Join on `id` column |
| **Clean** | Split category strings, convert to binary columns, drop duplicates |
| **Store** | Write cleaned DataFrame to SQLite `DisasterResponse.db` |

### ML Pipeline (`models/train_classifier.py`)

| Step | Details |
|---|---|
| **Tokenise** | NLTK word tokeniser + stop-word removal + lemmatisation |
| **Vectorise** | TF-IDF with unigrams and bigrams |
| **Classify** | `MultiOutputClassifier` wrapping `RandomForestClassifier` (36 labels) |
| **Evaluate** | Per-category F1, precision, recall via `classification_report` |
| **Serialise** | Save fitted pipeline to `classifier.pkl` via `joblib` |

### Web App (`app/run.py`)

- Built with **Flask** + **Jinja2** templates
- Input form sends POST → model predicts → results highlighted on `go.html`
- Landing page shows **Plotly** charts: message genre distribution and category frequency

---

## Dataset

- **~26,000 real disaster messages** sourced from Figure Eight (Appen)
- Messages collected from actual disaster events (earthquakes, floods, storms)
- 36 binary labels: `related`, `request`, `offer`, `aid_related`, `medical_help`, `medical_products`, `search_and_rescue`, `security`, `military`, `water`, `food`, `shelter`, `clothing`, `money`, `missing_people`, `refugees`, `death`, `other_aid`, and more

---

## Model Performance

The trained classifier achieves solid F1 scores across most categories. High-frequency categories (`related`, `aid_related`) reach F1 > 0.80; rare categories (`offer`, `tools`) have lower recall due to class imbalance — a known challenge in multi-label disaster response NLP.

To view full per-category metrics after training:

```bash
python models/train_classifier.py data/DisasterResponse.db models/classifier.pkl
```

Metrics print to stdout at the end of training.

---

## Troubleshooting

| Issue | Fix |
|---|---|
| `ModuleNotFoundError: nltk` | Run `pip install nltk` then `python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet')"` |
| `classifier.pkl not found` | Run step 3 (train) before step 4 (web app) |
| Port 3001 already in use | Edit `app/run.py` → change `port=3001` to any free port |
| Slow training | Reduce `n_estimators` in `train_classifier.py` for a quick smoke test |

---

## Tech Stack

| Component | Library |
|---|---|
| ETL & Data | `pandas`, `sqlalchemy`, `sqlite3` |
| NLP | `nltk` (tokenise, lemmatise, stopwords) |
| ML | `scikit-learn` (TF-IDF, MultiOutputClassifier, RandomForest) |
| Web | `flask`, `jinja2` |
| Visualisation | `plotly` |

---

## Authors

**Devansh Awasthi** — NLP pipeline design, model training, Flask integration  
**Yash Sharma** — ETL pipeline, data cleaning, category engineering  
**Ananya Singh** — Web interface, Plotly visualisations, deployment

---

## License

MIT License — free to use, modify, and distribute with attribution.

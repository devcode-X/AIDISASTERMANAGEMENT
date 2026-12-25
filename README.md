# Disaster message classification

**Maintained by Devansh Awasthi** · [Classify a message in your browser](https://devcode-x.github.io/AIDISASTERMANAGEMENT/)

Run `python app/export_web.py` to regenerate the web classifier after retraining. GitHub Pages publishes `master/docs`.

An offline educational Flask app for exploring topic labels in historical Figure Eight messages. The model cannot contact emergency services. Do not use it to route real incidents.

## Run

Activate a Python 3.12 virtual environment at the repository root.

```sh
python -m pip install -r requirements.txt pytest
python -m pytest app/test_local.py -q
python app/run.py
```

Open [127.0.0.1:3001](http://127.0.0.1:3001). The app fits TF-IDF and one linear classifier per topic at startup using the bundled SQLite database. No network downloads or legacy pickle loading are required. The original training scripts and notebooks are historical material with separate dependencies.

## Reproduce the evaluation

Run `python app/local_model.py`. It excludes invalid related labels, duplicate messages and constant categories before a seeded 80/20 split. The vectorizer is fitted on training text only. The evaluation uses 20,792 training messages, 5,198 test messages and 35 topics. The interactive app subsequently trains on the full corpus.

| Micro F1 | Macro F1 |
| --- | --- |
| 0.673 | 0.324 |

See [per-topic support and F1](evaluation.csv). Rare topics are especially difficult. A random split of historical messages cannot establish performance in a new disaster.

## Provenance

The original interface linked to [Udacity](https://www.udacity.com/) and [abg3's Disaster Response ML Project](https://github.com/abg3/Disaster-Response-ML-Project). Data credit goes to Figure Eight. The prior README credited Devansh Awasthi for NLP, Yash Sharma for ETL and Ananya Singh for the web interface. It identified the code license as MIT. Confirm upstream terms and dataset permissions before redistribution.


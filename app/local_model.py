"""Offline classification on the bundled Figure Eight corpus."""
import sqlite3
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline


def corpus():
    path = Path(__file__).resolve().parents[1] / 'data' / 'DisasterResponse.db'
    with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) as db:
        df = pd.read_sql_query('SELECT * FROM Disasters WHERE related IN (0,1)', db)
    df = df.dropna(subset=['message']).drop_duplicates('message')
    labels = df.drop(columns=['id', 'message', 'original', 'genre'])
    return df.message, labels.loc[:, labels.nunique() > 1]


def train(text, labels):
    return make_pipeline(
        TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=30000),
        OneVsRestClassifier(SGDClassifier(random_state=42, max_iter=100)),
    ).fit(text, labels.to_numpy())


if __name__ == '__main__':
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split
    x, y = corpus()
    a, b, c, d = train_test_split(x, y, test_size=.2, random_state=42)
    pred = train(a, c).predict(b)
    print(len(a), len(b), len(y.columns))
    import csv
    with open(Path(__file__).resolve().parents[1] / 'evaluation.csv', 'w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['topic', 'test positives', 'F1'])
        writer.writerows(zip(y.columns, d.sum(), f1_score(d, pred, average=None, zero_division=0)))
    for avg in ('micro', 'macro'):
        print(avg, f1_score(d, pred, average=avg, zero_division=0))

"""Export coefficients only. Raw messages never go into the web distribution."""
import json
from pathlib import Path
import numpy as np
from local_model import train, corpus

x, y = corpus()
vectorizer, classifier = train(x, y)
destination = Path(__file__).resolve().parents[1] / "docs"
destination.mkdir(exist_ok=True)
coeff = np.stack([e.coef_[0] for e in classifier.estimators_])
params = dict(words=vectorizer.get_feature_names_out().tolist(),
              idf=vectorizer.idf_.tolist(), labels=list(y.columns),
              counts=y.sum().tolist(), examples=len(x),
              bias=[e.intercept_[0] for e in classifier.estimators_])
(destination / "model.json").write_text(json.dumps(params), encoding="utf8")
coeff.T.astype("<f4").tofile(destination / "weights.bin")
for query in ["We need food and clean water after the flood.", "Earthquake destroyed homes."]:
    print(query, list(y.columns[classifier.predict(vectorizer.transform([query]))[0].astype(bool)]))

"""Read-only TF-IDF inference over exported linear classifiers."""
from collections import Counter
import json
import math
from pathlib import Path
import re
import struct

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

router = APIRouter()
root = Path(__file__).resolve().parent.parent / "docs"
model = json.loads((root / "model.json").read_text(encoding="utf8"))
vocabulary = {term: i for i, term in enumerate(model["words"])}
weights = (root / "weights.bin").read_bytes()
n = len(model["labels"])
if n != 35 or len(weights) != 4 * n * len(vocabulary):
    raise RuntimeError("Invalid classifier weights")


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    text: str = Field(min_length=2, max_length=1200)


@router.post("/api/disaster")
def classify(body: Message):
    if re.search(r"@|\d{7,}", body.text):
        raise HTTPException(422, "Use fictional examples without contact information.")
    tokens = re.findall(r"\w{2,}", body.text.lower())
    counts = Counter(t for t in tokens if t in vocabulary)
    if not counts:
        raise HTTPException(422, "No recognized words. Try a longer English example.")
    vector = {t: (1 + math.log(c)) * model["idf"][vocabulary[t]] for t, c in counts.items()}
    norm = math.hypot(*vector.values())
    topics = []
    for j, label in enumerate(model["labels"]):
        parts = [(v / norm * struct.unpack_from("<f", weights, 4 * (n * vocabulary[t] + j))[0], t)
                 for t, v in vector.items()]
        margin = model["bias"][j] + sum(x for x, _ in parts)
        if margin > 0:
            topics.append(dict(label=label, margin=round(margin, 5),
                               evidence=[t for x, t in sorted(parts, reverse=True)[:3] if x > 0]))
    return dict(model="TF-IDF + linear SGD", recognized=sum(counts.values()), tokens=len(tokens),
                topics=sorted(topics, key=lambda item: -item["margin"]))

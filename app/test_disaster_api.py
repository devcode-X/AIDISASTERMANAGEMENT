"""Regression fixtures for the hosted classifier. Requires pytest, FastAPI and httpx."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from disaster_api import router

app = FastAPI()
app.include_router(router)
client = TestClient(app)


@pytest.mark.parametrize("text,count,topics", [
    ("We need food and clean water after the flood.", 9,
     dict(aid_related=3.41142, floods=3.20031, related=3.18532, weather_related=2.8883,
          food=2.81016, water=2.72895, direct_report=1.63884, request=1.5151)),
    ("Earthquake destroyed homes and damaged roads.", 6,
     dict(related=3.70599, weather_related=3.17461, buildings=2.75035, earthquake=2.692,
          transport=1.69169, aid_related=0.59728)),
    ("WATER water Water!", 3, dict(water=8.04244, related=2.11123, aid_related=1.82244,
                                   request=0.55613, direct_report=0.07623)),
    ("I love pizza and the football game", 6, {})])
def test_fixed(text, count, topics):
    body = client.post("/api/disaster", json={"text": text}).json()
    assert (body["recognized"], [t["label"] for t in body["topics"]]) == (count, list(topics))
    assert {t["label"]: t["margin"] for t in body["topics"]} == pytest.approx(topics, abs=2e-5)


@pytest.mark.parametrize("bad", ["", "a", " ", "a" * 1201, "zzzzqqqq", "water a@b.test",
                                 "water 5550100", 5, None, ["water"]])
def test_invalid(bad):
    assert client.post("/api/disaster", json={"text": bad}).status_code == 422


def test_extra_field():
    assert client.post("/api/disaster", json={"text": "water", "extra": 1}).status_code == 422

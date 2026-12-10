"""Tests for app.py. Put this file next to app.py and run: pytest

MLflow is replaced with a tiny in-memory model, so no server, credentials or
network are needed (works the same locally and in CI).
"""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import mlflow
import mlflow.models
import mlflow.sklearn
import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

APP_DIR = Path(__file__).resolve().parent

TRAIN = [
    ("my card has not arrived", "card_arrival"),
    ("where is my new card", "card_arrival"),
    ("card still not here", "card_arrival"),
    ("i lost my card", "lost_or_stolen_card"),
    ("my card was stolen", "lost_or_stolen_card"),
    ("card missing and stolen", "lost_or_stolen_card"),
    ("what is the exchange rate", "exchange_rate"),
    ("exchange rate for dollars", "exchange_rate"),
    ("currency exchange rate today", "exchange_rate"),
]
LABELS = {label for _, label in TRAIN}


@pytest.fixture
def loaded(monkeypatch):
    """Import app.py with MLflow faked. Returns (module, TestClient, URIs loaded)."""
    texts, labels = zip(*TRAIN)
    fake_model = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=200)).fit(texts, labels)
    uris = []

    monkeypatch.chdir(APP_DIR)                      # app.py mounts ./static
    monkeypatch.syspath_prepend(str(APP_DIR))
    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(mlflow.sklearn, "load_model", lambda uri: uris.append(uri) or fake_model)
    monkeypatch.setattr(mlflow.models, "get_model_info",
                        lambda uri: SimpleNamespace(flavors={}, signature=None, run_id="test"))

    spec = importlib.util.spec_from_file_location("website_under_test", APP_DIR / "website.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module, TestClient(module.app), uris


# ---- 1. predictions: output format and valid edge inputs --------------------

def test_prediction_output_format(loaded):
    _, client, _ = loaded
    r = client.post("/api/classify", json={"text": "my card has not arrived"})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"intent", "confidence", "top"}
    assert 1 <= len(body["top"]) <= 5
    scores = [t["score"] for t in body["top"]]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert body["intent"] == body["top"][0]["label"] == "card_arrival"
    assert body["confidence"] == body["top"][0]["score"]


@pytest.mark.parametrize("text", [
    "   my card has not arrived   ",   # surrounding whitespace is trimmed
    "a" * 2000,                        # exactly at the length limit
    "¿Dónde está mi tarjeta? 🙂",       # non-ASCII
    "!!! ??? 123",                     # no known vocabulary
    "   ",                             # whitespace only: currently accepted, must not crash
])
def test_valid_edge_inputs_still_return_a_prediction(loaded, text):
    _, client, _ = loaded
    r = client.post("/api/classify", json={"text": text})
    assert r.status_code == 200
    assert r.json()["intent"] in LABELS


# ---- 2. malformed input is rejected -----------------------------------------

@pytest.mark.parametrize("payload", [
    {},                      # missing field
    {"text": ""},            # empty
    {"text": None},          # null
    {"text": ["a", "b"]},    # wrong type
    {"text": "a" * 2001},    # over the limit
])
def test_malformed_input_is_rejected(loaded, payload):
    _, client, _ = loaded
    assert client.post("/api/classify", json=payload).status_code == 422


def test_non_json_body_is_rejected(loaded):
    _, client, _ = loaded
    r = client.post("/api/classify", content="not json",
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 422


# ---- 3. the approved (champion) model is what gets loaded -------------------

def test_loads_the_champion_alias_not_latest(loaded):
    module, _, uris = loaded
    assert uris == [module.MODEL_URI]          # loaded exactly once, from the configured URI
    assert module.MODEL_URI.startswith("models:/")
    assert module.MODEL_URI.endswith("@champion")
    # A newer candidate version never changes this URI, because it names the alias,
    # not "latest" or a version number; the registry decides what @champion points to.


# ---- 4. promotion rule ------------------------------------------------------

CHAMPION = {"macro_f1": 0.90, "accuracy": 0.91}


def m(f1, acc):
    return {"macro_f1": f1, "accuracy": acc}


@pytest.mark.parametrize("candidate", [
    m(0.92, 0.93),     # clearly better
    m(0.906, 0.91),    # just above the F1 threshold
    m(0.95, 0.905),    # accuracy dipped slightly, within tolerance
])
def test_candidate_that_passes_is_promoted(loaded, candidate):
    assert loaded[0].should_promote(candidate, CHAMPION) is True


@pytest.mark.parametrize("candidate", [
    m(0.85, 0.86),             # worse
    m(0.90, 0.91),             # identical
    m(0.902, 0.92),            # gain too small
    m(0.95, 0.88),             # F1 up but accuracy collapsed
    m(float("nan"), 0.95),     # broken evaluation
])
def test_candidate_that_fails_is_not_promoted(loaded, candidate):
    assert loaded[0].should_promote(candidate, CHAMPION) is False


def test_first_model_is_promoted_when_no_champion_exists(loaded):
    assert loaded[0].should_promote(m(0.5, 0.5), None) is True

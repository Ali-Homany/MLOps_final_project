"""Tests for app/website.py using the real trained model.

Run from the repo root:
    MODEL_URI=models:/banking-intent-classifier@champion pytest tests/
  or with a local model directory:
    MODEL_PATH=path/to/model_artifact pytest tests/
"""
import importlib.util
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import mlflow
import mlflow.sklearn
import pytest
from fastapi.testclient import TestClient

APP_DIR = Path(__file__).resolve().parents[1] / "app"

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


class FakeRegistry:
    """Stands in for MlflowClient. Version 8 is a newer candidate; champion still points to 7."""

    versions: ClassVar[dict] = {"7": {"champion"}, "8": set()}
    lookups: ClassVar[list] = []

    def get_model_version_by_alias(self, name, alias):
        FakeRegistry.lookups.append((name, alias))
        version = next(v for v, aliases in self.versions.items() if alias in aliases)
        return SimpleNamespace(name=name, version=version)


def import_website():
    spec = importlib.util.spec_from_file_location("website_under_test", APP_DIR / "website.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def loaded(monkeypatch):
    """Import app/website.py with MLflow faked. Returns (module, TestClient, URIs loaded)."""
    texts, labels = zip(*TRAIN)
    fake_model = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=200)).fit(texts, labels)
    uris = []

    monkeypatch.delenv("MODEL_URI", raising=False)       # a value in the shell must not change the test
    monkeypatch.setenv("RENDER_GIT_COMMIT", "abc123")
    monkeypatch.setattr(FakeRegistry, "lookups", [])
    monkeypatch.setattr(mlflow, "MlflowClient", FakeRegistry)
    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(mlflow.sklearn, "load_model", lambda uri: uris.append(uri) or fake_model)

    module = import_website()
    yield module, TestClient(module.app), uris


def test_api_classify_real_model_response_schema(loaded_real):
    module, client, _ = loaded_real
    r = client.post("/api/classify", json={"text": "what is the exchange rate today"})

    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"intent", "confidence", "top"}
    assert 1 <= len(body["top"]) <= 5
    assert body["intent"] in set(module.model.classes_)
    assert body["intent"] == body["top"][0]["label"]
    assert body["confidence"] == body["top"][0]["score"]

    scores = [item["score"] for item in body["top"]]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)


# ---- 2. Edge inputs on the real model ---------------------------------------

@pytest.mark.parametrize("text", [
    "   my card has not arrived   ",
    "a" * 2000,
    "¿Dónde está mi tarjeta? 🙂",
    "!!! ??? 123",
    "   ",
])
def test_real_model_handles_valid_edge_inputs(loaded_real, text):
    module, client, _ = loaded_real
    r = client.post("/api/classify", json={"text": text})
    assert r.status_code == 200
    assert r.json()["intent"] in set(module.model.classes_)


# ---- 3. Input validation (422) ----------------------------------------------

@pytest.mark.parametrize("payload", [
    {},
    {"text": ""},
    {"text": None},
    {"text": ["card"]},
    {"text": "a" * 2001},
])
def test_malformed_input_rejected_422(loaded_real, payload):
    _, client, _ = loaded_real
    assert client.post("/api/classify", json=payload).status_code == 422


def test_invalid_json_rejected_422(loaded_real):
    _, client, _ = loaded_real
    r = client.post(
        "/api/classify",
        content="not valid json",
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 422


# ---- 3. the approved (champion) model is what gets loaded -------------------

def test_loads_the_champion_version_not_the_newer_candidate(loaded):
    module, _, uris = loaded
    # the app asked the registry for the champion alias (not "latest")...
    assert FakeRegistry.lookups == [(module.MODEL_NAME, "champion")]
    # ...and loaded that concrete version once, even though version 8 is newer
    assert module.MODEL_VERSION == "7"
    assert module.MODEL_URI == f"models:/{module.MODEL_NAME}/7"
    assert uris == [module.MODEL_URI]


def test_model_uri_override_skips_the_registry(loaded, monkeypatch):
    _, _, uris = loaded
    monkeypatch.setenv("MODEL_URI", "/model")        # how CI starts the container with a test model
    lookups_before = len(FakeRegistry.lookups)
    module = import_website()
    assert module.MODEL_URI == "/model"
    assert module.MODEL_VERSION is None
    assert uris[-1] == "/model"
    assert len(FakeRegistry.lookups) == lookups_before


def test_model_info_and_readiness(loaded, monkeypatch):
    module, client, _ = loaded
    info = client.get("/model-info").json()
    assert info == {"model_name": module.MODEL_NAME, "alias": "champion", "model_version": "7",
                    "model_uri": module.MODEL_URI, "git_commit": "abc123"}

    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json() == {"status": "ready", "model_version": "7"}

    monkeypatch.setattr(module, "model", None)       # a model that cannot predict
    assert client.get("/ready").status_code == 503


# ---- 4. promotion rule ------------------------------------------------------

CHAMPION = {"macro_f1": 0.90, "accuracy": 0.91}


def m(f1, acc):
    return {"macro_f1": f1, "accuracy": acc}


@pytest.mark.parametrize("candidate", [
    m(0.92, 0.93),
    m(0.906, 0.91),
    m(0.95, 0.905),
])
def test_should_promote_accepts_qualifying_candidate(loaded_real, candidate):
    module, _, _ = loaded_real
    assert module.should_promote(candidate, CHAMPION) is True


@pytest.mark.parametrize("candidate", [
    m(0.85, 0.86),
    m(0.90, 0.91),
    m(0.902, 0.92),
    m(0.95, 0.88),
    m(float("nan"), 0.95),
])
def test_should_promote_rejects_non_qualifying_candidate(loaded_real, candidate):
    module, _, _ = loaded_real
    assert module.should_promote(candidate, CHAMPION) is False


def test_should_promote_accepts_first_model_when_no_champion(loaded_real):
    module, _, _ = loaded_real
    assert module.should_promote(m(0.5, 0.5), None) is True
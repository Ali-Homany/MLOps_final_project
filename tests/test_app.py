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

import mlflow
import mlflow.models
import mlflow.sklearn
import pytest
from fastapi.testclient import TestClient

APP_DIR = Path(__file__).resolve().parents[1] / "app"


def _resolve_target() -> tuple[str, str]:
    """Return (mode, location) where mode is 'path' or 'uri'."""
    model_path = os.environ.get("MODEL_PATH", "").strip()
    if model_path:
        return "path", model_path

    model_uri = os.environ.get("MODEL_URI", "").strip()
    if model_uri:
        return "uri", model_uri

    pytest.skip(
        "No real model configured. Set MODEL_URI (e.g. models:/banking-intent-classifier@champion) "
        "or MODEL_PATH to run tests against the real model."
    )


@pytest.fixture(scope="module")
def loaded_real():
    """Import app/website.py with the real model loaded."""
    mode, location = _resolve_target()
    loaded_uris = []

    if mode == "path":
        artifact_path = Path(location)
        assert artifact_path.exists(), f"MODEL_PATH does not exist: {artifact_path}"
        real_model = mlflow.sklearn.load_model(str(artifact_path))
        loaded_uris.append(str(artifact_path))

        orig_set_uri = mlflow.set_tracking_uri
        mlflow.set_tracking_uri = lambda uri: orig_set_uri(uri) if uri else None
        mlflow.sklearn.load_model = lambda uri: loaded_uris.append(uri) or real_model
        mlflow.models.get_model_info = lambda uri: SimpleNamespace(
            flavors=getattr(real_model, "_flavors", {"sklearn": {}}),
            signature=None,
            run_id="local_model_artifact",
        )
    else:
        orig_load = mlflow.sklearn.load_model

        def _tracked_load(uri):
            loaded_uris.append(uri)
            return orig_load(uri)

        mlflow.sklearn.load_model = _tracked_load

    spec = importlib.util.spec_from_file_location("website_real_model", APP_DIR / "website.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    client = TestClient(module.app)
    return module, client, loaded_uris


# ---- 1. Real model & prediction contract ------------------------------------

def test_real_model_loaded_and_has_classes(loaded_real):
    module, _, loaded_uris = loaded_real
    assert len(loaded_uris) == 1
    assert module.model is not None
    assert hasattr(module.model, "classes_")
    assert len(module.model.classes_) > 1


def test_real_predict_returns_valid_probability_distribution(loaded_real):
    module, _, _ = loaded_real
    ranked = module.predict("my new card has not arrived yet")

    assert len(ranked) == len(module.model.classes_)
    labels = [label for label, _ in ranked]
    probs = [prob for _, prob in ranked]

    assert set(labels) == set(module.model.classes_)
    assert probs == sorted(probs, reverse=True)
    assert all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in probs)
    assert math.isclose(sum(probs), 1.0, rel_tol=1e-4, abs_tol=1e-4)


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


# ---- 4. Promotion rule gate -------------------------------------------------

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
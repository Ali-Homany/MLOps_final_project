import math
import os
from pathlib import Path

import mlflow
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from mlflow import MlflowClient
from pydantic import BaseModel, Field

# Configuration comes from environment variables (a local .env file, GitHub secrets
# or Render env vars). MLflow reads MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME
# and MLFLOW_TRACKING_PASSWORD from the environment by itself.
try:
    from dotenv import load_dotenv

    load_dotenv(override=False)  # local development only; real env vars win
except ImportError:
    pass  # python-dotenv is not installed in production; env vars are set there

STATIC_DIR = Path(__file__).parent / "static"  # works from any working directory

MODEL_NAME = os.environ.get("MODEL_NAME", "banking-intent-classifier")
CHAMPION_ALIAS = "champion"
GIT_COMMIT = os.environ.get("RENDER_GIT_COMMIT")  # set by Render to the deployed commit


def resolve_model() -> tuple[str, str | None]:
    """Return (model URI, version) to load.

    MODEL_URI, if set, is used as is (CI points it at a local test model).
    Otherwise the champion alias is resolved to a concrete version, so the app
    knows exactly which registry version it serves.
    """
    if os.environ.get("MODEL_URI"):
        return os.environ["MODEL_URI"], None
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS).version
    return f"models:/{MODEL_NAME}/{version}", str(version)


MODEL_URI, MODEL_VERSION = resolve_model()
model = mlflow.sklearn.load_model(MODEL_URI)  # loaded once at startup
print(f"Loaded {MODEL_URI} (version {MODEL_VERSION}, commit {GIT_COMMIT})")

app = FastAPI()


class Query(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


def predict(text: str) -> list[tuple[str, float]]:
    """Return [(label, probability), ...] sorted high to low."""
    probs = model.predict_proba([text])[0]
    return sorted(
        zip(model.classes_, map(float, probs)),
        key=lambda x: x[1],
        reverse=True,
    )


def should_promote(candidate: dict, champion: dict | None,
                   min_f1_gain: float = 0.005, max_accuracy_drop: float = 0.01) -> bool:
    """Promote only if macro F1 improves enough and accuracy doesn't drop too much."""
    if champion is None:
        return True
    values = [candidate["macro_f1"], candidate["accuracy"],
              champion["macro_f1"], champion["accuracy"]]
    if not all(math.isfinite(v) for v in values):
        return False
    return (candidate["macro_f1"] - champion["macro_f1"] >= min_f1_gain
            and champion["accuracy"] - candidate["accuracy"] <= max_accuracy_drop)


@app.post("/api/classify")
def classify(q: Query):
    ranked = predict(q.text.strip())[:5]
    return {
        "intent": ranked[0][0],
        "confidence": ranked[0][1],
        "top": [{"label": l, "score": s} for l, s in ranked],
    }


@app.get("/model-info")
def model_info():
    """Which model this process serves, and which commit it was deployed from."""
    return {
        "model_name": MODEL_NAME,
        "alias": CHAMPION_ALIAS,
        "model_version": MODEL_VERSION,
        "model_uri": MODEL_URI,
        "git_commit": GIT_COMMIT,
    }


@app.get("/ready")
def ready():
    """200 only when the loaded model can actually make a prediction (Render health check)."""
    try:
        predict("readiness check")
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"model not ready: {exc}") from exc
    return {"status": "ready", "model_version": MODEL_VERSION}


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
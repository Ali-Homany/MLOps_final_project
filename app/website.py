import math
import os
from pathlib import Path

import mlflow
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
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
MODEL_URI = os.environ.get("MODEL_URI") or f"models:/{MODEL_NAME}@champion"

model = mlflow.sklearn.load_model(MODEL_URI)  # loaded once at startup
info = mlflow.models.get_model_info(MODEL_URI)
print(info.flavors)
print(info.signature)
print(info.run_id)
print("TRACKING:", mlflow.get_tracking_uri())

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


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
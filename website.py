import os

import mlflow
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# ---- FILL THESE IN ---------------------------------------------------------
MLFLOW_TRACKING_URI = "https://dagshub.com/Ali-Homany/MLOps_final_project.mlflow"
MLFLOW_TRACKING_USERNAME = "Ali-Homany"
MLFLOW_TRACKING_PASSWORD = "dagshub26"
MODEL_URI = "models:/banking-intent-classifier-dev@champion"
# -----------------------------------------------------------------------------

os.environ["MLFLOW_TRACKING_USERNAME"] = MLFLOW_TRACKING_USERNAME
os.environ["MLFLOW_TRACKING_PASSWORD"] = MLFLOW_TRACKING_PASSWORD
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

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
import math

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
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")
"""Save a tiny intent model to a folder, for the CI container smoke test.

CI runs this inside the app image (same mlflow / scikit-learn versions), then
starts the app with MODEL_URI pointing at the folder, so no DagsHub access is needed.

Usage:
    python scripts/make_test_model.py <output_dir>
"""
import sys

import mlflow.sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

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

if __name__ == "__main__":
    texts, labels = zip(*TRAIN)
    model = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=200)).fit(texts, labels)
    mlflow.sklearn.save_model(model, sys.argv[1])
    print(f"test model saved to {sys.argv[1]}")

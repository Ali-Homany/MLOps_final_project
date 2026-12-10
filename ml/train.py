"""Train the intent classifier on one dataset version and log the run to MLflow.

Logs: git commit SHA, dataset version and DVC hashes, hyperparameters, metrics,
the trained model and a per-class evaluation report.

The evaluation set (data/eval.csv) is only used to score the finished model.
It is never used to fit or tune anything.

Usage:
    python -m ml.train --dataset-version v1 --run-name baseline --register
    python -m ml.train --dataset-version v2 --run-name candidate --C 20 --ngram-max 2 --sublinear-tf
"""

import argparse
import os
import re
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline
MLFLOW_TRACKING_URI = "https://dagshub.com/Ali-Homany/MLOps_final_project.mlflow"
MLFLOW_TRACKING_USERNAME = "Ali-Homany"
MLFLOW_TRACKING_PASSWORD = "dagshub26"
MODEL_URI = "models:/banking-intent-classifier-dev@champion"
# -----------------------------------------------------------------------------

os.environ["MLFLOW_TRACKING_USERNAME"] = MLFLOW_TRACKING_USERNAME
os.environ["MLFLOW_TRACKING_PASSWORD"] = MLFLOW_TRACKING_PASSWORD
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

model = mlflow.sklearn.load_model(MODEL_URI)
EXPERIMENT = os.environ.get("MLFLOW_EXPERIMENT", "banking-intent")
DATA_DIR = Path("data")
TEXT_COL = "text"
LABEL_COL = "category"


@dataclass
class Params:
    C: float = 1.0
    ngram_max: int = 1
    sublinear_tf: bool = False
    max_iter: int = 1000


@dataclass
class TrainResult:
    run_id: str
    metrics: dict
    tags: dict


def dvc_md5(csv_path: Path) -> str:
    """Read the DVC content hash from the data file's .dvc pointer."""
    pointer = csv_path.with_name(csv_path.name + ".dvc")
    if not pointer.exists():
        raise FileNotFoundError(f"No DVC pointer {pointer}. Run `dvc add {csv_path}` first.")
    match = re.search(r"md5:\s*([0-9a-f]+)", pointer.read_text())
    if not match:
        raise ValueError(f"No md5 hash found in {pointer}")
    return match.group(1)


def git_sha() -> str:
    # GitHub Actions provides the commit being built; locally ask git.
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def git_is_dirty() -> bool:
    out = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
    ).stdout
    return bool(out.strip())


def build_model(params: Params):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, params.ngram_max), sublinear_tf=params.sublinear_tf),
        LogisticRegression(C=params.C, max_iter=params.max_iter),
    )


def train_and_log(dataset_version: str, params: Params, run_name: str | None = None) -> TrainResult:
    train_path = DATA_DIR / f"train_{dataset_version}.csv"
    eval_path = DATA_DIR / "eval.csv"
    train, evaluation = pd.read_csv(train_path), pd.read_csv(eval_path)

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name) as run:
        tags = {
            "git_sha": git_sha(),
            "git_dirty": str(git_is_dirty()),
            "dataset_version": dataset_version,
            "dvc_train_md5": dvc_md5(train_path),
            "dvc_eval_md5": dvc_md5(eval_path),
        }
        mlflow.set_tags(tags)
        mlflow.log_params({**asdict(params), "dataset_version": dataset_version})

        model = build_model(params)
        start = time.perf_counter()
        model.fit(train[TEXT_COL], train[LABEL_COL])
        fit_seconds = time.perf_counter() - start

        predicted = model.predict(evaluation[TEXT_COL])
        metrics = {
            "macro_f1": f1_score(evaluation[LABEL_COL], predicted, average="macro"),
            "accuracy": accuracy_score(evaluation[LABEL_COL], predicted),
            "fit_seconds": fit_seconds,
            "n_train": len(train),
            "n_eval": len(evaluation),
        }
        mlflow.log_metrics(metrics)

        report = classification_report(
            evaluation[LABEL_COL], predicted, output_dict=True, zero_division=0
        )
        mlflow.log_text(pd.DataFrame(report).T.to_csv(), "eval_report.csv")
        mlflow.sklearn.log_model(model, "model")

    return TrainResult(run_id=run.info.run_id, metrics=metrics, tags=tags)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-version", required=True, help="e.g. v1 or v2")
    parser.add_argument("--run-name")
    parser.add_argument("--C", type=float, default=Params.C)
    parser.add_argument("--ngram-max", type=int, default=Params.ngram_max)
    parser.add_argument("--sublinear-tf", action="store_true")
    parser.add_argument("--register", action="store_true", help="register the model in the registry")
    args = parser.parse_args()

    params = Params(C=args.C, ngram_max=args.ngram_max, sublinear_tf=args.sublinear_tf)
    result = train_and_log(args.dataset_version, params, args.run_name)
    print(f"run_id={result.run_id}")
    print(f"macro_f1={result.metrics['macro_f1']:.4f} accuracy={result.metrics['accuracy']:.4f}")

    if args.register:
        from ml.registry import register_run  # imported here so plain training needs no registry

        version = register_run(
            result.run_id,
            tags={
                "dataset_version": args.dataset_version,
                "macro_f1": f"{result.metrics['macro_f1']:.4f}",
                "git_sha": result.tags["git_sha"],
            },
        )
        print(f"registered version={version}")


if __name__ == "__main__":
    main()

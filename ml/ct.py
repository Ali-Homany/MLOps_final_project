"""Continuous training for one dataset release.

Steps (each is logged to one MLflow run tagged run_type=ct):
  1. validate the selected dataset (stop here, exit code 1, if it is invalid)
  2. load the current champion and score it on the held-out evaluation set
  3. apply the retraining rule (ml.promotion.should_retrain)
  4. train a candidate on the selected training split (nested MLflow run)
  5. compare candidate vs champion on the same held-out rows (ml.promotion.decide)
  6. if it passes: register it with approved=true and move the champion alias;
     otherwise keep the champion and log the reason

Refreshing the live app and verifying it are done by the CT workflow after this.

Usage:
    python -m ml.ct --dataset-version v2
    python -m ml.ct --dataset-version v2 --C 0.01      # deliberately weak candidate
"""
import argparse
import sys
from dataclasses import asdict

import mlflow
import pandas as pd
from sklearn.metrics import f1_score

from ml import registry
from ml.promotion import (
    DEFAULT_GATES,
    HIGHER_IS_BETTER,
    PRIMARY_METRIC,
    Gates,
    decide,
    should_retrain,
)
from ml.train import (
    DATA_DIR,
    EXPERIMENT,
    LABEL_COL,
    TEXT_COL,
    Params,
    git_sha,
    train_and_log,
)
from ml.validate import validate_files

# Candidate hyperparameters chosen on training data only (never on eval.csv).
CANDIDATE_PARAMS = Params(C=20.0, ngram_max=2, sublinear_tf=True)


def score_version(name: str, version: int) -> float:
    """Macro-F1 of a registered model version on the held-out evaluation set."""
    model = mlflow.sklearn.load_model(f"models:/{name}/{version}")
    evaluation = pd.read_csv(DATA_DIR / "eval.csv")
    predicted = model.predict(evaluation[TEXT_COL])
    return float(f1_score(evaluation[LABEL_COL], predicted, average="macro"))


def run_ct(
    dataset_version: str,
    params: Params = CANDIDATE_PARAMS,
    gates: Gates = DEFAULT_GATES,
    name: str = registry.MODEL_NAME,
) -> dict:
    """Run the CT steps and return a summary. `outcome` is one of:
    invalid_data, skipped, rejected, promoted."""
    summary = {
        "dataset_version": dataset_version,
        "model_name": name,
        "outcome": None,
        "reason": None,
        "previous_version": None,
        "champion_version": None,
        "champion_macro_f1": None,
        "candidate_macro_f1": None,
        "candidate_run_id": None,
    }

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"ct-{dataset_version}") as ct_run:
        mlflow.set_tags(
            {
                "run_type": "ct",
                "git_sha": git_sha(),
                "dataset_version": dataset_version,
                "model_name": name,
            }
        )
        mlflow.log_params(
            {
                "gate_floor": gates.floor,
                "gate_min_improvement": gates.min_improvement,
                "primary_metric": PRIMARY_METRIC,
                "higher_is_better": HIGHER_IS_BETTER,
                **{f"candidate_{k}": v for k, v in asdict(params).items()},
            }
        )

        # 1. validate the release
        problems = validate_files(dataset_version, DATA_DIR)
        if problems:
            summary.update(outcome="invalid_data", reason="; ".join(problems))
            return _finish(summary)

        # 2. score the current champion on the held-out set
        champion_version = registry.get_champion_version(name)
        champion_score = None
        champion_dataset = None
        if champion_version is not None:
            champion_dataset = registry.version_tags(champion_version, name).get(
                "dataset_version", "unknown"
            )
            champion_score = score_version(name, champion_version)
        summary.update(
            previous_version=champion_version,
            champion_version=champion_version,
            champion_macro_f1=champion_score,
        )

        # 3. retraining rule
        retrain = should_retrain(champion_dataset, dataset_version, champion_score, gates)
        if not retrain.retrain:
            summary.update(outcome="skipped", reason=retrain.reason)
            return _finish(summary)

        # 4. train the candidate
        result = train_and_log(
            dataset_version,
            params,
            run_name=f"candidate-{dataset_version}",
            nested=True,
        )
        candidate_score = result.metrics[PRIMARY_METRIC]
        summary.update(candidate_macro_f1=candidate_score, candidate_run_id=result.run_id)

        # 5. compare on the same held-out rows
        decision = decide(champion_score, candidate_score, gates)

        # 6. promote or keep the champion
        if decision.promote:
            new_version = registry.register_run(
                result.run_id,
                name,
                tags={
                    registry.APPROVED_TAG: "true",
                    "dataset_version": dataset_version,
                    PRIMARY_METRIC: f"{candidate_score:.4f}",
                    "git_sha": result.tags["git_sha"],
                    "ct_run_id": ct_run.info.run_id,
                },
            )
            registry.set_champion(new_version, name)
            summary.update(outcome="promoted", champion_version=new_version)
        else:
            summary.update(outcome="rejected")
        summary["reason"] = f"{retrain.reason}; {decision.reason}"
        return _finish(summary)


def _finish(summary: dict) -> dict:
    """Log the decision on the active CT run and return the summary."""
    mlflow.set_tags(
        {
            "outcome": summary["outcome"],
            "reason": summary["reason"][:5000],
            "previous_version": str(summary["previous_version"]),
            "champion_version": str(summary["champion_version"]),
        }
    )
    for key in ("champion_macro_f1", "candidate_macro_f1"):
        if summary[key] is not None:
            mlflow.log_metric(key, summary[key])
    mlflow.log_dict(summary, "ct_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-version", required=True, help="e.g. v1 or v2")
    parser.add_argument("--C", type=float, default=CANDIDATE_PARAMS.C)
    parser.add_argument("--ngram-max", type=int, default=CANDIDATE_PARAMS.ngram_max)
    parser.add_argument(
        "--no-sublinear-tf", action="store_true", help="disable sublinear TF scaling"
    )
    args = parser.parse_args()

    params = Params(C=args.C, ngram_max=args.ngram_max, sublinear_tf=not args.no_sublinear_tf)
    summary = run_ct(args.dataset_version, params)

    for key, value in summary.items():
        print(f"{key}: {value}")
    registry.write_github_outputs(
        outcome=summary["outcome"],
        previous_version=summary["previous_version"],
        champion_version=summary["champion_version"],
    )
    if summary["outcome"] == "invalid_data":
        sys.exit(1)  # stops the workflow before any production change


if __name__ == "__main__":
    main()

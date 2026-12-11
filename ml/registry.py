"""MLflow Model Registry helpers: register a run's model and manage the champion alias.

The tracking server comes from the MLFLOW_TRACKING_URI environment variable
(plus MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD for DagsHub).

A version that passed the CT gates carries the tag approved=true.

CLI:
    python -m ml.registry champion                    # show the current champion version
    python -m ml.registry set-champion --version 3    # move the alias manually
"""
import argparse
import os

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

MODEL_NAME = os.environ.get("MODEL_NAME", "banking-intent-classifier")
CHAMPION_ALIAS = "champion"
APPROVED_TAG = "approved"


def register_run(run_id: str, name: str = MODEL_NAME, tags: dict | None = None) -> int:
    """Register the model logged by `run_id` as a new version; return its number."""
    version = mlflow.register_model(f"runs:/{run_id}/model", name)
    client = MlflowClient()
    for key, value in (tags or {}).items():
        client.set_model_version_tag(name, version.version, key, str(value))
    return int(version.version)


def set_champion(version: int, name: str = MODEL_NAME) -> None:
    """Point the champion alias at `version`."""
    MlflowClient().set_registered_model_alias(name, CHAMPION_ALIAS, str(version))


def get_champion_version(name: str = MODEL_NAME) -> int | None:
    """Return the version the champion alias points to, or None if there is none yet.

    Reads the model's alias list instead of calling get_model_version_by_alias:
    DagsHub answers a missing model or alias there with INVALID_PARAMETER_VALUE,
    which cannot be told apart from a real error.
    """
    try:
        model = MlflowClient().get_registered_model(name)
    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None  # model not registered yet: first release
        raise  # auth or network problems must not look like "no champion"
    version = model.aliases.get(CHAMPION_ALIAS)
    return int(version) if version is not None else None


def version_tags(version: int, name: str = MODEL_NAME) -> dict:
    return dict(MlflowClient().get_model_version(name, str(version)).tags)


def write_github_outputs(**values) -> None:
    """Expose values to later GitHub Actions steps (no-op outside Actions)."""
    path = os.environ.get("GITHUB_OUTPUT")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as fh:
        fh.writelines(f"{key}={'' if value is None else value}\n" for key, value in values.items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("champion", help="print the current champion version")
    setter = sub.add_parser("set-champion", help="move the champion alias")
    setter.add_argument("--version", type=int, required=True)
    reg = sub.add_parser("register", help="register an existing run's model as a new version")
    reg.add_argument("--run-id", required=True)
    args = parser.parse_args()

    if args.command == "register":
        print(f"registered {MODEL_NAME} -> version {register_run(args.run_id)}")
    elif args.command == "set-champion":
        set_champion(args.version)
        print(f"{MODEL_NAME}@{CHAMPION_ALIAS} -> version {get_champion_version()}")
    else:
        print(f"{MODEL_NAME}@{CHAMPION_ALIAS} -> version {get_champion_version()}")

if __name__ == "__main__":
    main()

"""Data contract checks for a dataset release. A failure stops the CT run before
anything in production is touched.

Checks:
  - both tables have the columns `text` and `category`
  - enough rows in train and eval
  - no missing or empty text, no missing labels
  - every train label exists in the eval set, and every eval class appears in train
  - train/eval separation: no text appears in both

Usage:
    python -m ml.validate --dataset-version v2     # exit code 1 if invalid
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

TEXT_COL = "text"
LABEL_COL = "category"
MIN_TRAIN_ROWS = 500
MIN_EVAL_ROWS = 500


def _sample(items: set, limit: int = 5) -> str:
    shown = sorted(items)[:limit]
    return ", ".join(map(str, shown)) + (" ..." if len(items) > limit else "")


def validate_dataset(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    min_train_rows: int = MIN_TRAIN_ROWS,
    min_eval_rows: int = MIN_EVAL_ROWS,
) -> list[str]:
    """Return a list of problems; an empty list means the release is valid."""
    problems: list[str] = []
    tables = (("train", train, min_train_rows), ("eval", evaluation, min_eval_rows))

    for name, df, _ in tables:
        missing = [c for c in (TEXT_COL, LABEL_COL) if c not in df.columns]
        if missing:
            problems.append(f"{name}: missing columns {missing}")
    if problems:
        return problems  # the checks below need both columns

    for name, df, minimum in tables:
        if len(df) < minimum:
            problems.append(f"{name}: only {len(df)} rows (minimum {minimum})")
        n_missing = int(df[TEXT_COL].isna().sum() + df[LABEL_COL].isna().sum())
        if n_missing:
            problems.append(f"{name}: {n_missing} missing text/label values")
        n_empty = int((df[TEXT_COL].dropna().astype(str).str.strip() == "").sum())
        if n_empty:
            problems.append(f"{name}: {n_empty} empty text values")

    train_labels = set(train[LABEL_COL].dropna())
    eval_labels = set(evaluation[LABEL_COL].dropna())
    unknown = train_labels - eval_labels
    if unknown:
        problems.append(f"train has labels not present in eval: {_sample(unknown)}")
    absent = eval_labels - train_labels
    if absent:
        problems.append(f"classes missing from train: {_sample(absent)}")

    overlap = set(train[TEXT_COL].dropna()) & set(evaluation[TEXT_COL].dropna())
    if overlap:
        problems.append(
            f"train/eval leakage: {len(overlap)} texts appear in both ({_sample(overlap, 3)})"
        )
    return problems


def validate_files(dataset_version: str, data_dir: Path = Path("data")) -> list[str]:
    train_path = data_dir / f"train_{dataset_version}.csv"
    eval_path = data_dir / "eval.csv"
    missing = [str(p) for p in (train_path, eval_path) if not p.exists()]
    if missing:
        return [f"file not found: {m}" for m in missing]
    return validate_dataset(pd.read_csv(train_path), pd.read_csv(eval_path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-version", required=True)
    args = parser.parse_args()

    problems = validate_files(args.dataset_version)
    if problems:
        print(f"INVALID dataset {args.dataset_version}:")
        for problem in problems:
            print(f"  - {problem}")
        sys.exit(1)
    print(f"OK: dataset {args.dataset_version} passes the data contract")


if __name__ == "__main__":
    main()

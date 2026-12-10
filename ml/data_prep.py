"""Build the Banking77 dataset versions used by the project.

Outputs (default folder: data/):
  eval.csv      held-out evaluation set (official Banking77 test split).
                Never used for training or tuning.
  train_v1.csv  stratified sample of the training split (first usable dataset).
  train_v2.csv  v1 plus the remaining training rows (a new batch of labeled data).

The script is deterministic: same source files + same seed -> same CSVs.

Usage:
    python -m ml.data_prep            # writes into data/
    python -m ml.data_prep --out data
"""
import argparse
import hashlib
import io
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SOURCE_BASE = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    "master/banking_data"
)
TEXT_COL = "text"
LABEL_COL = "category"
V1_SIZE = 3000
SEED = 42


def download(name: str) -> tuple[pd.DataFrame, str]:
    """Download one source CSV; return the table and its sha256 (for README_data)."""
    with urllib.request.urlopen(f"{SOURCE_BASE}/{name}") as resp:
        raw = resp.read()
    return pd.read_csv(io.BytesIO(raw)), hashlib.sha256(raw).hexdigest()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[[TEXT_COL, LABEL_COL]].dropna().copy()
    df[TEXT_COL] = df[TEXT_COL].str.strip()
    df[LABEL_COL] = df[LABEL_COL].str.strip()
    return df[df[TEXT_COL] != ""].reset_index(drop=True)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    # Fixed line endings so the DVC hash is identical on Windows and Linux.
    df.to_csv(path, index=False, lineterminator="\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data", help="output folder (default: data)")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_raw, train_sha = download("train.csv")
    test_raw, test_sha = download("test.csv")
    train, eval_df = clean(train_raw), clean(test_raw)

    # Train/eval separation: no text may appear in both.
    overlap = train[TEXT_COL].isin(set(eval_df[TEXT_COL]))
    train = train[~overlap].reset_index(drop=True)

    # v1: stratified sample, so all 77 classes are present. v2: v1 + the rest.
    v1, rest = train_test_split(
        train, train_size=V1_SIZE, stratify=train[LABEL_COL], random_state=SEED
    )
    v1 = v1.reset_index(drop=True)
    rest = rest.reset_index(drop=True)
    v2 = pd.concat([v1, rest], ignore_index=True)

    assert len(v2) == len(train)
    assert set(v1[TEXT_COL]) <= set(v2[TEXT_COL])
    assert not set(v2[TEXT_COL]) & set(eval_df[TEXT_COL])

    write_csv(eval_df, out / "eval.csv")
    write_csv(v1, out / "train_v1.csv")
    write_csv(v2, out / "train_v2.csv")

    print(f"source train.csv sha256: {train_sha}")
    print(f"source test.csv  sha256: {test_sha}")
    print(f"train rows after cleaning: {len(train) + int(overlap.sum())}")
    print(f"dropped from train (text also in eval): {int(overlap.sum())}")
    print(f"eval.csv      {len(eval_df):>6} rows, {eval_df[LABEL_COL].nunique()} classes")
    print(f"train_v1.csv  {len(v1):>6} rows, {v1[LABEL_COL].nunique()} classes")
    print(f"train_v2.csv  {len(v2):>6} rows, {v2[LABEL_COL].nunique()} classes")


if __name__ == "__main__":
    main()

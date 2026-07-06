from __future__ import annotations
"""
data/loader.py
--------------
Loads claims_history.csv and current_claims.csv into DataFrames.
Does NO transformations — raw data only.
"""

import pandas as pd
from pathlib import Path


def load_history(path: Union[str, Path]) -> pd.DataFrame:
    """
    Load the historical claims file.

    Args:
        path: Path to claims_history.csv

    Returns:
        DataFrame with raw columns including 'split', 'is_denied', 'denial_reason'.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if required columns are missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"History file not found: {path}")

    df = pd.read_csv(path)

    required = {
        "claim_id", "split", "is_denied", "payer_id", "payer_type",
        "visit_type", "total_billed", "expected_payment",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in history file: {missing}")

    print(f"[loader] Loaded {len(df):,} historical claims — denial rate: {df['is_denied'].mean():.1%}")
    return df


def load_current(path: Union[str, Path]) -> pd.DataFrame:
    """
    Load the current (unlabelled) claims file.

    Args:
        path: Path to current_claims.csv

    Returns:
        DataFrame without 'split', 'is_denied', or 'denial_reason'.

    Raises:
        FileNotFoundError: if the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Current claims file not found: {path}")

    df = pd.read_csv(path)
    print(f"[loader] Loaded {len(df):,} current claims to score.")
    return df


def split_history(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split historical claims into train / validation / test using the
    provided 'split' column. Never creates its own split.

    Args:
        df: Raw history DataFrame (must contain 'split' column).

    Returns:
        (train_df, val_df, test_df) — each still contains all raw columns.
    """
    train = df[df["split"] == "train"].copy()
    val   = df[df["split"] == "validation"].copy()
    test  = df[df["split"] == "test"].copy()

    print(
        f"[loader] Split sizes — "
        f"train: {len(train):,} ({train['is_denied'].mean():.1%} denied)  |  "
        f"val: {len(val):,} ({val['is_denied'].mean():.1%})  |  "
        f"test: {len(test):,} ({test['is_denied'].mean():.1%})"
    )
    return train, val, test

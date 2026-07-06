from __future__ import annotations
"""
preprocessing/features.py
--------------------------
Feature engineering and encoding.

Rules:
- Never touches 'is_denied' or 'denial_reason' (leakage guard).
- Never touches 'claim_id' (non-predictive identifier).
- Stateless transformations only — no fit/transform state is stored here;
  encoding alignment is handled explicitly.
"""

import pandas as pd

# Columns that must never be used as model inputs
LEAKAGE_COLS = {"is_denied", "denial_reason"}
ID_COLS      = {"claim_id"}
META_COLS    = {"split", "service_month"}

# Raw numeric/binary features used directly
NUM_FEATURES = [
    "total_billed",
    "expected_payment",
    "num_procedures",
    "num_diagnoses",
    "prior_auth_required",
    "has_prior_auth",
    "is_in_network",
    "days_to_submit",
    "missing_documentation_flag",
    "eligibility_verified",
    "referral_required",
    "referral_present",
]

# Categorical features to one-hot encode
CAT_FEATURES = ["payer_id", "payer_type", "visit_type"]

# Engineered feature names (added by engineer_features)
ENGINEERED_FEATURES = [
    "auth_gap",
    "referral_gap",
    "billed_ratio",
    "late_submit",
    "risk_flags",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add engineered features to a claims DataFrame.
    Safe to call on both history and current claims.

    New columns added:
        auth_gap     — prior auth required but not on file (binary)
        referral_gap — referral required but not on file (binary)
        billed_ratio — total_billed / (expected_payment + 1)
        late_submit  — 1 if days_to_submit > 30
        risk_flags   — sum of all binary red-flag columns

    Args:
        df: Raw claims DataFrame (history or current).

    Returns:
        Copy of df with 5 extra columns.
    """
    d = df.copy()

    d["auth_gap"] = (
        (d["prior_auth_required"] == 1) & (d["has_prior_auth"] == 0)
    ).astype(int)

    d["referral_gap"] = (
        (d["referral_required"] == 1) & (d["referral_present"] == 0)
    ).astype(int)

    d["billed_ratio"] = d["total_billed"] / (d["expected_payment"] + 1)

    d["late_submit"] = (d["days_to_submit"] > 30).astype(int)

    d["risk_flags"] = (
        d["auth_gap"]
        + d["referral_gap"]
        + d["missing_documentation_flag"]
        + (1 - d["eligibility_verified"])
        + (1 - d["is_in_network"])
    )

    return d


def encode(
    df: pd.DataFrame,
    reference_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    One-hot encode categorical features and align to a reference column set.

    Args:
        df: Claims DataFrame (after engineer_features).
        reference_columns: Column list from the training DataFrame.
            If provided, the output is aligned to this list (filling
            any missing columns with 0). Pass None on the training set;
            pass training columns on val/test/current.

    Returns:
        Encoded DataFrame aligned to reference_columns (if given).
    """
    df_enc = pd.get_dummies(df, columns=CAT_FEATURES, drop_first=False)

    if reference_columns is not None:
        # Add missing columns, drop extra columns, keep order
        for col in reference_columns:
            if col not in df_enc.columns:
                df_enc[col] = 0
        df_enc = df_enc[reference_columns]

    return df_enc


def get_feature_columns(encoded_df: pd.DataFrame) -> list[str]:
    """
    Return all model-input feature columns from an encoded DataFrame,
    excluding leakage columns, id columns, and meta columns.

    Args:
        encoded_df: DataFrame after encode().

    Returns:
        Sorted list of feature column names safe to pass to the model.
    """
    exclude = LEAKAGE_COLS | ID_COLS | META_COLS
    return [c for c in encoded_df.columns if c not in exclude]

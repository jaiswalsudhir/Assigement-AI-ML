from __future__ import annotations
"""
scoring/scorer.py
-----------------
Score current claims and produce the predictions_current_claims.csv deliverable.

Risk tiers
----------
  High   >= 0.65
  Medium  0.40 – 0.65
  Low    < 0.40

top_risk_factors
----------------
Approximated per-claim as global feature importance × |feature value|.
Replace with SHAP for production-grade per-claim attribution.
"""

import numpy as np
import pandas as pd
from pathlib import Path


TIER_HIGH   = 0.65
TIER_MEDIUM = 0.40


def _risk_tier(prob: float) -> str:
    if prob >= TIER_HIGH:
        return "High"
    elif prob >= TIER_MEDIUM:
        return "Medium"
    return "Low"


def _top_risk_factors(
    row: pd.Series,
    importance: pd.Series,
    n: int = 3,
) -> str:
    """
    Return the top-n feature names by (importance × |value|) for one claim.

    Args:
        row:        Feature values for a single claim (pd.Series).
        importance: Global feature importance series indexed by feature name.
        n:          Number of top features to return.

    Returns:
        Comma-separated string of top feature names.
    """
    contrib = importance * row.abs()
    top = contrib.sort_values(ascending=False).head(n).index.tolist()
    return ", ".join(top)


def score(
    model,
    X_current: pd.DataFrame,
    claim_ids: pd.Series,
    importance: pd.Series,
    threshold: float,
    n_risk_factors: int = 3,
) -> pd.DataFrame:
    """
    Score all current claims and return the predictions DataFrame.

    Args:
        model:          Fitted sklearn estimator.
        X_current:      Encoded feature matrix for current claims.
        claim_ids:      claim_id Series aligned to X_current.
        importance:     Feature importance Series (from evaluate.feature_importance).
        threshold:      Decision threshold for predicted_denial.
        n_risk_factors: Number of top risk factors to list per claim.

    Returns:
        DataFrame sorted by denial_probability descending with columns:
          claim_id, denial_probability, predicted_denial,
          risk_tier, top_risk_factors
    """
    probs = model.predict_proba(X_current)[:, 1]
    preds = (probs >= threshold).astype(int)

    # Per-claim risk factors
    risk_factors = X_current.apply(
        lambda row: _top_risk_factors(row, importance, n=n_risk_factors),
        axis=1,
    )

    out = pd.DataFrame({
        "claim_id":           claim_ids.values,
        "denial_probability": probs,
        "predicted_denial":   preds,
        "risk_tier":          [_risk_tier(p) for p in probs],
        "top_risk_factors":   risk_factors.values,
    })
    out = out.sort_values("denial_probability", ascending=False).reset_index(drop=True)

    tier_counts = out["risk_tier"].value_counts()
    print(
        f"[scorer] Scored {len(out):,} claims — "
        f"High: {tier_counts.get('High', 0)}  "
        f"Medium: {tier_counts.get('Medium', 0)}  "
        f"Low: {tier_counts.get('Low', 0)}"
    )
    return out


def save_predictions(predictions: pd.DataFrame, output_path: Union[str, Path]) -> Path:
    """
    Save the predictions DataFrame to CSV.

    Args:
        predictions:  DataFrame from score().
        output_path:  Full path for the output CSV.

    Returns:
        Path to the saved file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)
    print(f"[scorer] Predictions saved → {output_path}")
    return output_path

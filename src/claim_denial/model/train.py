"""
model/train.py
--------------
Train candidate models and return the best one.

Three models are always compared:
  1. Logistic Regression (baseline)
  2. Random Forest
  3. Gradient Boosting

A calibrated version of the best model is also trained (Platt scaling).
The selection criterion is Denial Capture Rate at top 25% on the
validation set — the metric that matches the team's operational constraint.
"""

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score


# ── helpers ───────────────────────────────────────────────────────────────────

def _capture_at_k(y_true: pd.Series, probs: np.ndarray, k: float = 0.25) -> float:
    """
    Denial Capture Rate at top k% of the ranked list.

    Of all claims that will actually be denied, what fraction appear
    in the top-k% of our probability ranking?

    Args:
        y_true: True binary labels (1 = denied).
        probs:  Predicted denial probabilities.
        k:      Fraction of claims to inspect (default 0.25 = top 25%).

    Returns:
        Capture rate as a float in [0, 1].
    """
    n_top = max(1, int(len(probs) * k))
    top_idx = np.argsort(probs)[::-1][:n_top]
    return float(y_true.iloc[top_idx].sum() / y_true.sum())


def _eval_single(
    name: str,
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> dict:
    """
    Fit a model and return its validation metrics.

    Returns:
        dict with keys: name, model, probs, auc, ap, capture25
    """
    model.fit(X_train, y_train)
    probs   = model.predict_proba(X_val)[:, 1]
    auc     = roc_auc_score(y_val, probs)
    ap      = average_precision_score(y_val, probs)
    capture = _capture_at_k(y_val, probs, k=0.25)

    print(
        f"  {name:<42} AUC={auc:.4f}  AP={ap:.4f}  Capture@25%={capture:.1%}"
    )
    return dict(name=name, model=model, probs=probs, auc=auc, ap=ap, capture25=capture)


# ── public API ────────────────────────────────────────────────────────────────

def build_candidates() -> dict:
    """
    Return a dict of {name: unfitted_model} for all candidate models.
    Hyperparameters are fixed here; adjust this function to tune them.
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=1.0, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8,
            class_weight="balanced", random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=300, max_depth=4,
            learning_rate=0.05, subsample=0.8, random_state=42
        ),
    }


def train_and_select(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[object, dict, pd.DataFrame]:
    """
    Train all candidate models, apply calibration to the best one,
    and return the winner.

    Selection criterion: highest Denial Capture Rate at top 25%
    on the validation set.

    Args:
        X_train, y_train: Training features and labels.
        X_val,   y_val:   Validation features and labels.

    Returns:
        (best_model, best_metrics, comparison_df)

        best_model   — fitted, calibrated sklearn estimator
        best_metrics — dict with auc, ap, capture25 on validation
        comparison_df — DataFrame summarising all candidates
    """
    print("\n[train] Comparing candidate models on validation set:")
    candidates = build_candidates()

    results = []
    for name, model in candidates.items():
        res = _eval_single(name, model, X_train, y_train, X_val, y_val)
        results.append(res)

    # Pick best by Capture@25%
    best = max(results, key=lambda r: r["capture25"])
    best_base_model = best["model"]

    # Calibrate the winner (Platt scaling via 5-fold CV on training set)
    print(f"\n[train] Best base model: '{best['name']}' — calibrating with Platt scaling ...")
    cal_model = CalibratedClassifierCV(best_base_model, method="sigmoid", cv=5)
    cal_model.fit(X_train, y_train)

    cal_probs   = cal_model.predict_proba(X_val)[:, 1]
    cal_auc     = roc_auc_score(y_val, cal_probs)
    cal_ap      = average_precision_score(y_val, cal_probs)
    cal_capture = _capture_at_k(y_val, cal_probs, k=0.25)

    print(
        f"  {'Calibrated ' + best['name']:<42} AUC={cal_auc:.4f}  "
        f"AP={cal_ap:.4f}  Capture@25%={cal_capture:.1%}  ← SELECTED"
    )

    best_metrics = dict(
        name=f"Calibrated {best['name']}",
        auc=cal_auc, ap=cal_ap, capture25=cal_capture
    )

    # Comparison table (includes calibrated model)
    rows = [
        {
            "Model": r["name"],
            "Val AUC": round(r["auc"], 4),
            "Val Avg Precision": round(r["ap"], 4),
            "Capture @25%": f"{r['capture25']:.1%}",
            "Selected": "",
        }
        for r in results
    ]
    rows.append({
        "Model": f"Calibrated {best['name']} ★",
        "Val AUC": round(cal_auc, 4),
        "Val Avg Precision": round(cal_ap, 4),
        "Capture @25%": f"{cal_capture:.1%}",
        "Selected": "✓",
    })
    comparison_df = pd.DataFrame(rows)

    return cal_model, best_metrics, comparison_df

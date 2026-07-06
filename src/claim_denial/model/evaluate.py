from __future__ import annotations
"""
model/evaluate.py
-----------------
Evaluate a trained model on the test set and produce diagnostic plots.

Functions:
    evaluate_test()   — compute test metrics and print a report
    plot_diagnostics()— confusion matrix, PR curve, calibration curve
    feature_importance() — coefficient / importance plot
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve


def _capture_at_k(y_true: pd.Series, probs: np.ndarray, k: float = 0.25) -> float:
    n_top = max(1, int(len(probs) * k))
    top_idx = np.argsort(probs)[::-1][:n_top]
    return float(y_true.iloc[top_idx].sum() / y_true.sum())


def evaluate_test(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    k: float = 0.25,
) -> dict:
    """
    Compute all test-set metrics and print a human-readable report.

    Args:
        model:  Fitted sklearn estimator with predict_proba.
        X_test: Test features.
        y_test: True test labels.
        k:      Top-k fraction for capture rate (default 0.25).

    Returns:
        dict with keys: probs, threshold, preds, auc, ap, capture, brier
    """
    probs = model.predict_proba(X_test)[:, 1]

    # Threshold = 75th percentile of test scores
    # (mirrors the validation-set approach)
    threshold = float(np.percentile(probs, 100 * (1 - k)))
    preds = (probs >= threshold).astype(int)

    auc     = roc_auc_score(y_test, probs)
    ap      = average_precision_score(y_test, probs)
    capture = _capture_at_k(y_test, probs, k=k)
    brier   = brier_score_loss(y_test, probs)

    print(f"\n[evaluate] ── Test Set Results ──────────────────────────")
    print(f"  ROC-AUC:               {auc:.4f}")
    print(f"  Average Precision:     {ap:.4f}")
    print(f"  Brier Score:           {brier:.4f}  (lower is better)")
    print(f"  Denial Capture @{k:.0%}:  {capture:.1%}  "
          f"(vs {k:.0%} random → {capture/k:.2f}× lift)")
    print(f"  Threshold (top {k:.0%}):   {threshold:.4f}")
    print(f"\n  Classification Report (threshold = {threshold:.4f}):")
    print(classification_report(y_test, preds, target_names=["Paid", "Denied"]))

    return dict(
        probs=probs, threshold=threshold, preds=preds,
        auc=auc, ap=ap, capture=capture, brier=brier,
    )


def plot_diagnostics(
    y_test: pd.Series,
    probs: np.ndarray,
    preds: np.ndarray,
    threshold: float,
    output_dir: Union[str, Path],
    filename: str = "diagnostics.png",
) -> Path:
    """
    Save a three-panel diagnostic figure:
        Left  — confusion matrix
        Centre — Precision-Recall curve
        Right  — Calibration curve

    Args:
        y_test, probs, preds: From evaluate_test().
        threshold:            Decision threshold used for preds.
        output_dir:           Directory to save the figure.
        filename:             Output filename.

    Returns:
        Path to the saved file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle("Model Diagnostics — Test Set", fontsize=13, fontweight="bold")

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm = confusion_matrix(y_test, preds)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Paid", "Denied"], yticklabels=["Paid", "Denied"],
        ax=axes[0]
    )
    axes[0].set_title(f"Confusion Matrix\n(threshold = {threshold:.3f})")
    axes[0].set_ylabel("Actual")
    axes[0].set_xlabel("Predicted")

    # ── Precision-Recall curve ────────────────────────────────────────────────
    prec, rec, _ = precision_recall_curve(y_test, probs)
    axes[1].plot(rec, prec, color="steelblue", lw=2, label="Model")
    axes[1].axhline(
        y_test.mean(), color="gray", linestyle="--",
        label=f"Baseline ({y_test.mean():.1%})"
    )
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend(fontsize=8)

    # ── Calibration curve ─────────────────────────────────────────────────────
    fraction_pos, mean_pred = calibration_curve(y_test, probs, n_bins=8)
    axes[2].plot(mean_pred, fraction_pos, marker="o", color="coral", label="Model")
    axes[2].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect")
    axes[2].set_xlabel("Mean Predicted Probability")
    axes[2].set_ylabel("Fraction of Positives")
    axes[2].set_title("Calibration Curve")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    out_path = output_dir / filename
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[evaluate] Diagnostics saved → {out_path}")
    return out_path


def feature_importance(
    model,
    feature_cols: list[str],
    output_dir: Union[str, Path],
    top_n: int = 15,
    filename: str = "feature_importance.png",
) -> tuple[pd.Series, Path]:
    """
    Extract and plot feature importances (or coefficients for linear models).

    Args:
        model:        Fitted estimator (CalibratedClassifierCV or base estimator).
        feature_cols: List of feature names matching the model's training columns.
        output_dir:   Directory to save the figure.
        top_n:        How many top features to show.
        filename:     Output filename.

    Returns:
        (importance_series, plot_path)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Unwrap CalibratedClassifierCV if needed
    base = model
    if hasattr(model, "estimator"):
        base = model.estimator
    elif hasattr(model, "calibrated_classifiers_"):
        # Average coefficients across folds for calibrated models
        base = model.calibrated_classifiers_[0].estimator

    if hasattr(base, "feature_importances_"):
        imp = pd.Series(base.feature_importances_, index=feature_cols)
        label = "Feature Importance"
    elif hasattr(base, "coef_"):
        imp = pd.Series(base.coef_[0], index=feature_cols)
        label = "Coefficient (logistic regression)"
    else:
        print("[evaluate] Model type not supported for feature importance plot.")
        return pd.Series(dtype=float), None

    imp_sorted = imp.abs().sort_values(ascending=False).head(top_n)
    imp_signed = imp[imp_sorted.index]

    fig, ax = plt.subplots(figsize=(8, 6))
    colors_list = ["#2563EB" if v >= 0 else "#EF4444" for v in imp_signed.sort_values()]
    imp_signed.sort_values().plot(kind="barh", ax=ax, color=colors_list)
    ax.set_title(f"Top {top_n} Features — {label}")
    ax.axvline(0, color="black", linewidth=0.8)
    plt.tight_layout()

    out_path = output_dir / filename
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[evaluate] Feature importance saved → {out_path}")

    return imp, out_path

from __future__ import annotations
"""
pipeline.py
-----------
Top-level pipeline that wires all modules together.

Usage
-----
    python -m claim_denial.pipeline                        # default paths
    python -m claim_denial.pipeline --help                 # show options

Steps executed in order
-----------------------
  1. Load data               (data.loader)
  2. EDA                     (utils.eda)
  3. Feature engineering     (preprocessing.features)
  4. Encoding + alignment    (preprocessing.features)
  5. Train & select model    (model.train)
  6. Test set evaluation     (model.evaluate)
  7. Score current claims    (scoring.scorer)
  8. LLM explanations        (explain.llm)
  9. Save predictions CSV
"""

import argparse
from pathlib import Path

from claim_denial.data.loader import load_history, load_current, split_history
from claim_denial.utils.eda import print_summary, plot_eda
from claim_denial.preprocessing.features import (
    engineer_features, encode, get_feature_columns,
)
from claim_denial.model.train import train_and_select
from claim_denial.model.evaluate import evaluate_test, plot_diagnostics, feature_importance
from claim_denial.scoring.scorer import score, save_predictions
from claim_denial.explain.llm import explain_top_n


def run(
    history_path: Union[str, Path],
    current_path: Union[str, Path],
    output_dir:   Union[str, Path],
    top_n_explain: int = 10,
    llm_provider:  str = "auto",
    skip_eda:      bool = False,
) -> None:
    """
    Execute the full pipeline end-to-end.

    Args:
        history_path:   Path to claims_history.csv
        current_path:   Path to current_claims.csv
        output_dir:     Directory for all outputs
        top_n_explain:  Number of top-risk claims to explain
        llm_provider:   "auto" | "anthropic" | "template"
        skip_eda:       Skip EDA figures (faster for re-runs)
    """
    output_dir  = Path(output_dir)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 1 · LOAD DATA")
    print("=" * 60)
    hist = load_history(history_path)
    curr = load_current(current_path)
    train_raw, val_raw, test_raw = split_history(hist)

    # ── 2. EDA ────────────────────────────────────────────────────────────────
    if not skip_eda:
        print("\n" + "=" * 60)
        print("STEP 2 · EXPLORATORY DATA ANALYSIS")
        print("=" * 60)
        print_summary(hist)
        plot_eda(hist, figures_dir)

    # ── 3 & 4. Feature engineering + encoding ─────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3 · FEATURE ENGINEERING & ENCODING")
    print("=" * 60)
    train_fe = engineer_features(train_raw)
    val_fe   = engineer_features(val_raw)
    test_fe  = engineer_features(test_raw)
    curr_fe  = engineer_features(curr)

    # Encode training set — defines the reference column set
    train_enc = encode(train_fe)
    feat_cols = get_feature_columns(train_enc)
    print(f"[pipeline] Total features: {len(feat_cols)}")

    # Encode val / test / current aligned to training columns
    val_enc  = encode(val_fe,  reference_columns=train_enc.columns.tolist())
    test_enc = encode(test_fe, reference_columns=train_enc.columns.tolist())
    curr_enc = encode(curr_fe, reference_columns=train_enc.columns.tolist())

    X_train = train_enc[feat_cols];  y_train = train_raw["is_denied"].values
    X_val   = val_enc[feat_cols];    y_val   = val_raw["is_denied"]
    X_test  = test_enc[feat_cols];   y_test  = test_raw["is_denied"]
    X_curr  = curr_enc[feat_cols]

    # ── 5. Train & select model ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 4 · MODEL TRAINING & SELECTION")
    print("=" * 60)
    import pandas as pd
    best_model, val_metrics, comparison_df = train_and_select(
        pd.DataFrame(X_train, columns=feat_cols), pd.Series(y_train),
        X_val, y_val,
    )
    print("\n[pipeline] Model comparison:\n", comparison_df.to_string(index=False))

    # ── 6. Test evaluation ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 5 · TEST SET EVALUATION")
    print("=" * 60)
    test_results = evaluate_test(best_model, X_test, y_test)

    plot_diagnostics(
        y_test, test_results["probs"], test_results["preds"],
        test_results["threshold"], figures_dir,
    )

    imp, _ = feature_importance(best_model, feat_cols, figures_dir)

    # ── 7. Score current claims ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 6 · SCORE CURRENT CLAIMS")
    print("=" * 60)
    predictions = score(
        model=best_model,
        X_current=X_curr,
        claim_ids=curr["claim_id"],
        importance=imp,
        threshold=test_results["threshold"],
    )

    # ── 8. LLM explanations ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 7 · GENERATE LLM EXPLANATIONS")
    print("=" * 60)
    predictions = explain_top_n(
        predictions=predictions,
        current_claims=curr,
        n=top_n_explain,
        provider=llm_provider,
    )

    # ── 9. Save ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 8 · SAVE OUTPUT")
    print("=" * 60)
    save_predictions(predictions, output_dir / "predictions_current_claims.csv")

    # Final summary
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Val  Capture@25%:  {val_metrics['capture25']:.1%}")
    print(f"  Test AUC:          {test_results['auc']:.4f}")
    print(f"  Test Avg Prec:     {test_results['ap']:.4f}")
    print(f"  Test Capture@25%:  {test_results['capture']:.1%}")
    print(f"  Threshold:         {test_results['threshold']:.4f}")
    print(f"  Outputs →          {output_dir}")


# ── CLI entry point ───────────────────────────────────────────────────────────

def _parse_args():
    parser = argparse.ArgumentParser(
        description="Claim Denial Risk Prediction Pipeline"
    )
    parser.add_argument("--history",  default="claims_history.csv",
                        help="Path to claims_history.csv")
    parser.add_argument("--current",  default="current_claims.csv",
                        help="Path to current_claims.csv")
    parser.add_argument("--output",   default="outputs",
                        help="Output directory for predictions and figures")
    parser.add_argument("--top-n",    type=int, default=10,
                        help="Number of top-risk claims to explain (default 10)")
    parser.add_argument("--llm",      default="auto",
                        choices=["auto", "anthropic", "template"],
                        help="LLM provider for explanations")
    parser.add_argument("--skip-eda", action="store_true",
                        help="Skip EDA figures (faster re-runs)")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run(
        history_path  = args.history,
        current_path  = args.current,
        output_dir    = args.output,
        top_n_explain = args.top_n,
        llm_provider  = args.llm,
        skip_eda      = args.skip_eda,
    )

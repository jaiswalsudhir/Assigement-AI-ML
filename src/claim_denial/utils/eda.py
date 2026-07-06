from __future__ import annotations
"""
utils/eda.py
------------
Exploratory data analysis helpers.
Produces one summary figure and prints key stats to stdout.
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path


def print_summary(df: pd.DataFrame) -> None:
    """Print key denial-rate stats to stdout."""
    print("\n[eda] ── Data Summary ────────────────────────────────────")
    print(f"  Overall denial rate: {df['is_denied'].mean():.1%}")

    print("\n  Denial rate by payer_type:")
    for pt, rate in df.groupby("payer_type")["is_denied"].mean().sort_values(ascending=False).items():
        print(f"    {pt:<25} {rate:.1%}")

    print("\n  Denial rate by visit_type:")
    for vt, rate in df.groupby("visit_type")["is_denied"].mean().sort_values(ascending=False).items():
        print(f"    {vt:<25} {rate:.1%}")

    print("\n  Prior auth gap effect:")
    for (req, has), rate in df.groupby(["prior_auth_required", "has_prior_auth"])["is_denied"].mean().items():
        print(f"    auth_required={req}  auth_on_file={has}  → {rate:.1%} denied")

    denied   = df[df["is_denied"] == 1]["days_to_submit"].mean()
    paid     = df[df["is_denied"] == 0]["days_to_submit"].mean()
    miss_yes = df[df["missing_documentation_flag"] == 1]["is_denied"].mean()
    miss_no  = df[df["missing_documentation_flag"] == 0]["is_denied"].mean()
    print(f"\n  Avg days to submit — Denied: {denied:.1f}  |  Paid: {paid:.1f}")
    print(f"  Missing docs → denied: {miss_yes:.1%}  |  No missing docs: {miss_no:.1%}")


def plot_eda(df: pd.DataFrame, output_dir: Union[str, Path], filename: str = "eda.png") -> Path:
    """
    Save a 2×2 EDA figure covering the four most important denial patterns.

    Args:
        df:         Historical claims DataFrame (with 'is_denied').
        output_dir: Directory to save the figure.
        filename:   Output filename.

    Returns:
        Path to the saved figure.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    denial_by_payer = (
        df.groupby("payer_type")["is_denied"].mean().sort_values(ascending=False)
    )
    denial_by_visit = (
        df.groupby("visit_type")["is_denied"].mean().sort_values(ascending=False)
    )

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("Claim Denial — Exploratory Data Analysis", fontsize=14, fontweight="bold")

    denial_by_payer.plot(kind="bar", ax=axes[0, 0], color="steelblue")
    axes[0, 0].set_title("Denial Rate by Payer Type")
    axes[0, 0].set_ylabel("Denial Rate")
    axes[0, 0].set_xlabel("")
    axes[0, 0].tick_params(axis="x", rotation=20)

    denial_by_visit.plot(kind="bar", ax=axes[0, 1], color="coral")
    axes[0, 1].set_title("Denial Rate by Visit Type")
    axes[0, 1].set_ylabel("Denial Rate")
    axes[0, 1].set_xlabel("")
    axes[0, 1].tick_params(axis="x", rotation=20)

    axes[1, 0].boxplot(
        [df[df["is_denied"] == 0]["days_to_submit"],
         df[df["is_denied"] == 1]["days_to_submit"]],
        labels=["Paid", "Denied"],
    )
    axes[1, 0].set_title("Days to Submit by Outcome")
    axes[1, 0].set_ylabel("Days")

    missing = df.groupby(["missing_documentation_flag", "is_denied"]).size().unstack(fill_value=0)
    missing.plot(kind="bar", ax=axes[1, 1], stacked=True, color=["#4CAF50", "#F44336"])
    axes[1, 1].set_title("Missing Documentation vs Outcome")
    axes[1, 1].set_xlabel("Missing Documentation Flag")
    axes[1, 1].legend(["Paid", "Denied"])
    axes[1, 1].tick_params(axis="x", rotation=0)

    plt.tight_layout()
    out_path = output_dir / filename
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[eda] EDA figure saved → {out_path}")
    return out_path

# Claim Denial Risk Prediction — Ensemble Health Partners

A binary classifier that predicts whether a hospital claim will be denied, plus
plain-English (GenAI) explanations for the highest-risk claims. The model is
evaluated under the operational constraint that the review team can only inspect
the **top 25% of claims by risk**.

## Results at a glance

| Metric | Value |
|---|---|
| Model | Logistic Regression (scaled + sigmoid-calibrated) |
| Selected over | Random Forest, Gradient Boosting |
| Test ROC-AUC | 0.696 |
| Test Average Precision | 0.512 |
| **Denial capture @ top 25%** | **45.0% (1.80× lift over random)** |
| Risk tiers (current claims) | 122 High / 133 Medium / 245 Low |

## Repository structure

```
.
├── claim_denial_analysis.ipynb     # end-to-end pipeline (EDA → model → scoring → GenAI)
├── claims_history.csv              # labelled training data (3,200 rows)
├── current_claims.csv              # unlabelled claims to score (500 rows)
├── predictions_current_claims.csv  # OUTPUT: scored current claims + explanations
├── writeup.pdf                     # narrative write-up (approach, findings, decisions)
├── README.md                       # this file
└── requirements.txt                # Python dependencies
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
```

`requirements.txt`:

```
pandas
numpy
scikit-learn>=1.3
matplotlib
seaborn
jupyter
openai            # only needed for live GenAI explanations (Groq/Gemini)
```

## Reproduce

Run every cell top to bottom:

```bash
jupyter notebook claim_denial_analysis.ipynb
# or headless:
jupyter nbconvert --to notebook --execute --inplace claim_denial_analysis.ipynb
```

This regenerates `predictions_current_claims.csv` with calibrated probabilities,
risk tiers, per-claim risk factors, and explanations for the top 10 claims.

## GenAI explanations — choose any LLM (all free tiers, no card)

The explanation step auto-detects whichever API key is set. Set **one** before running:

| Provider | Get a key | Env var | Notes |
|---|---|---|---|
| Groq | https://console.groq.com | `GROQ_API_KEY` | free, no credit card; model `llama-3.3-70b-versatile` |
| Google Gemini | https://aistudio.google.com/apikey | `GEMINI_API_KEY` | free tier; model `gemini-2.5-flash` |
| Anthropic | https://console.anthropic.com | `ANTHROPIC_API_KEY` | small starting credit; model `claude-sonnet-4-6` |

```bash
export GROQ_API_KEY=gsk_...        # or GEMINI_API_KEY=...  (set in the SAME shell as jupyter)
jupyter nbconvert --to notebook --execute --inplace claim_denial_analysis.ipynb
```

Cell 10's first output reports the active provider (e.g. `LLM provider: GROQ_API_KEY  model=...`).
If **no** key is set, the notebook falls back to a deterministic, data-grounded template so it still
runs end-to-end — but the submitted `predictions_current_claims.csv` should be generated with a key
so the `explanation` column is genuinely model-written.

## Output schema — `predictions_current_claims.csv`

| Column | Description |
|---|---|
| `claim_id` | Claim identifier |
| `denial_probability` | Calibrated probability of denial (0–1) |
| `predicted_denial` | 1 if in the top-25% review bucket, else 0 |
| `risk_tier` | High / Medium / Low (validation-percentile cutoffs) |
| `top_risk_factors` | Per-claim risk drivers (signed logistic contributions) |
| `explanation` | 2–3 sentence plain-English explanation (LLM or template) |

## Method summary

- **Leakage control:** `is_denied` (target) and `denial_reason` (only populated after a denial) are
  excluded from all features, along with `claim_id` and `service_month`.
- **Feature engineering:** `auth_gap` and `referral_gap` (required-but-missing), `billed_ratio`,
  `late_submit`, and a composite `risk_flags` count. The gap features are the strongest signals.
- **Model selection:** logistic regression beat random forest and gradient boosting on ROC-AUC,
  Average Precision, *and* the operational Capture@25% on both validation and test. Probabilities are
  sigmoid-calibrated on validation.
- **Operational metric:** denial capture within the top 25% of claims by score, reflecting the review
  team's capacity. Risk-tier thresholds are fixed from validation percentiles before scoring current
  claims (no leakage into production-style outputs).

See `writeup.pdf` for the full narrative.

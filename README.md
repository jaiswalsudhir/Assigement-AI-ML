# Claim Denial Risk Prediction — Ensemble Health Partners

A modular Python pipeline that predicts whether a hospital claim will be denied before it is submitted, then generates plain-English explanations for the highest-risk claims using an LLM. The model is built around one real operational constraint: **the review team can only look at the top 25% of claims each day**.

---

## Results at a glance

| Metric | Value |
|---|---|
| Model | Calibrated Logistic Regression (Platt scaling) |
| Compared against | Random Forest, Gradient Boosting |
| Test ROC-AUC | **0.696** |
| Test Average Precision | **0.512** |
| **Denial Capture @ top 25%** | **45.0% — 1.80× lift over random** |
| Decision threshold | 0.244 (75th percentile of validation scores) |
| Test set denial rate | 26% (539 claims) |
| Precision on denied claims | 46% |
| Recall on denied claims | 49% |
| Current claims scored | 500 |
| Risk tiers | 122 High / 133 Medium / 245 Low |

---

## Project structure

```
.
├── src/
│   └── claim_denial/                  # installable Python package
│       ├── pipeline.py                # main entry point — runs all steps in order
│       ├── data/
│       │   └── loader.py              # load CSVs, split into train/val/test
│       ├── preprocessing/
│       │   └── features.py            # feature engineering + one-hot encoding
│       ├── model/
│       │   ├── train.py               # compare models, calibrate winner
│       │   └── evaluate.py            # test metrics, confusion matrix, PR curve
│       ├── scoring/
│       │   └── scorer.py              # score current claims, assign risk tiers
│       ├── explain/
│       │   └── llm.py                 # generate plain-English explanations
│       └── utils/
│           └── eda.py                 # summary stats + EDA charts
│
├── outputs/                           # created on first run
│   ├── predictions_current_claims.csv # scored claims sorted by denial probability
│   └── figures/                       # eda.png, diagnostics.png, feature_importance.png
│
├── claim_denial_analysis.ipynb        # same pipeline as an interactive notebook
├── claims_history.csv                 # 3,200 labelled historical claims
├── current_claims.csv                 # 500 unlabelled claims to score
├── writeup.pdf                        # full narrative write-up
├── setup.py                           # package install config
└── README.md                          # this file
```

---

## Setup

```bash
# 1. Clone or download the repo, then install the package
pip install -e .

# 2. (Optional) for live LLM explanations
pip install -e ".[llm]"

# 3. (Optional) for the notebook
pip install jupyter
```

That installs `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn` automatically.

---

## Run the pipeline

**From the command line (recommended):**

```bash
python -m claim_denial.pipeline
```

This runs all 8 steps and saves everything to `outputs/`.

**With custom options:**

```bash
python -m claim_denial.pipeline \
  --history claims_history.csv \
  --current current_claims.csv \
  --output  outputs \
  --top-n   10 \
  --llm     auto          # auto | anthropic | template

# Skip EDA charts for a faster re-run
python -m claim_denial.pipeline --skip-eda --llm template
```

**As a notebook:**

```bash
jupyter notebook claim_denial_analysis.ipynb
# or run headless:
python -m nbconvert --to notebook --execute --inplace claim_denial_analysis.ipynb
```

---

## Pipeline steps (in order)

| Step | Module | What it does |
|---|---|---|
| 1 | `data.loader` | Load `claims_history.csv` (3,200 claims, 21.6% denial rate) and `current_claims.csv` (500 claims). Split history into train / val / test using the provided `split` column — no custom resampling. |
| 2 | `utils.eda` | Print denial-rate stats by payer, visit type, and auth status. Save a 2×2 EDA chart. Key findings: Medicaid MCO 30.6% denial rate, missing auth → 46.5% denial rate, late submission and missing docs double denial risk. |
| 3 | `preprocessing.features` | Add 5 engineered features: `auth_gap`, `referral_gap`, `billed_ratio`, `late_submit`, `risk_flags`. One-hot encode categorical columns. Align val / test / current to training column set. |
| 4 | `model.train` | Train Logistic Regression (val AUC 0.714, Capture@25% 46.6%), Random Forest (0.675 / 44.7%), Gradient Boosting (0.658 / 43.7%). Apply Platt calibration to winner → **48.5% Capture@25%**. Select by Capture@25%. |
| 5 | `model.evaluate` | Test set: AUC 0.696, Avg Precision 0.512, Capture@25% 45.0% (1.80× lift). Threshold = 0.244. Save confusion matrix, PR curve, and calibration chart. |
| 6 | `scoring.scorer` | Score all 500 current claims. Assign `risk_tier` (High ≥ 0.65 → 122 claims / Medium → 133 / Low → 245) and `top_risk_factors` per claim. |
| 7 | `explain.llm` | Generate a 2–3 sentence plain-English explanation for the top 10 claims. Uses Anthropic API if `ANTHROPIC_API_KEY` is set; otherwise falls back to a data-grounded template. |
| 8 | `scoring.scorer` | Save `predictions_current_claims.csv`. |

---

## LLM explanations

Set your API key before running to get live explanations:

```bash
export ANTHROPIC_API_KEY="your-key-here"
python -m claim_denial.pipeline --llm anthropic
```

If no key is set, `--llm template` (the default `auto` fallback) generates deterministic explanations from the actual claim field values using the same prompt structure. The output file is identical — only the language quality differs.

Each explanation:
- Is grounded only in the claim's actual field values — nothing is made up
- Uses plain English with no billing jargon
- Gives one specific action to take before submitting
- States clearly that this is a risk estimate, not a guarantee

---

## Output file — `predictions_current_claims.csv`

| Column | Description |
|---|---|
| `claim_id` | Claim identifier (from current_claims.csv) |
| `denial_probability` | Model's estimated probability of denial (0–1) |
| `predicted_denial` | 1 if the claim is in the top-25% review bucket, else 0 |
| `risk_tier` | **High** ≥ 0.65 · **Medium** 0.40–0.65 · **Low** < 0.40 |
| `top_risk_factors` | The 3 features most responsible for this claim's score |
| `explanation` | Plain-English analyst note (top 10 claims only) |

---

## Key design decisions

**Why Logistic Regression?**
It beat Random Forest (val Capture@25% 44.7%) and Gradient Boosting (43.7%) on the metric that matters. After Platt calibration, it reached 48.5% Capture@25% on validation and 45.0% on the unseen test set — a 1.80× lift over random selection. Its coefficients are also directly interpretable: `auth_gap`, `risk_flags`, and `missing_documentation_flag` are the three strongest denial signals, and all three are fixable before submission.

**Why Capture@25% and not AUC?**
AUC treats all thresholds equally. But the review team has a fixed capacity — they can only check the top 25% of claims each day. The question that matters is: of all claims that will actually get denied, how many does the model put in that top quarter? In a 500-claim day with ~110 denials, the model surfaces about 50 of those 110 in the 125-claim review queue, versus 28 by chance.

**Why not 0.5 as the decision threshold?**
The threshold is set to the 75th percentile of validation scores (0.244), so exactly the top 25% of claims get flagged. This ties directly to the team's real-world capacity. At this threshold, the model achieves 46% precision and 49% recall on denied claims on the test set.

**Leakage prevention:**
`is_denied` (the target) and `denial_reason` (only known after a denial happens) are never used as model inputs. `claim_id` and `service_month` are also excluded.

---

## Full write-up

See `writeup.pdf` for the complete analysis: problem framing, EDA findings, model comparison, test results, LLM prompt design, and what we would improve with more time.

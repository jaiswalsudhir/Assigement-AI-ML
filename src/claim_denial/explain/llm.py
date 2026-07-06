"""
explain/llm.py
--------------
Generate plain-English explanations for high-risk claims using an LLM.

Supports:
  - Anthropic Claude API (if ANTHROPIC_API_KEY is set)
  - Deterministic template fallback (no API key needed)

The prompt is designed to be:
  1. Grounded only in actual claim field values — no invented facts.
  2. Plain English — no jargon.
  3. One specific recommended action.
  4. Explicit acknowledgement that this is a risk estimate.
  5. 2–3 sentences maximum.
"""

import os
import pandas as pd

# ── Prompt template ───────────────────────────────────────────────────────────

PROMPT_TEMPLATE = """\
You are a clinical revenue cycle analyst assistant. \
A machine learning model has flagged the following insurance claim as high-risk for denial.

Claim details:
- Claim ID: {claim_id}
- Payer: {payer_id} ({payer_type})
- Visit type: {visit_type}
- Total billed: ${total_billed:,.2f}
- Expected payment: ${expected_payment:,.2f}
- Prior auth required: {prior_auth_required} | Prior auth on file: {has_prior_auth}
- In-network provider: {is_in_network}
- Days to submit: {days_to_submit}
- Missing documentation: {missing_documentation_flag}
- Eligibility verified: {eligibility_verified}
- Referral required: {referral_required} | Referral on file: {referral_present}
- Model denial probability: {denial_probability:.0%}
- Top risk drivers: {top_risk_factors}

Write a 2–3 sentence plain-English explanation for a billing analyst. You must:
1. State the key risk reasons based ONLY on the data above.
2. Include exactly one specific recommended action before submission.
3. Acknowledge this is a risk estimate, not a guarantee of denial.
Do not invent facts. Use plain language — no medical or billing jargon.\
"""


# ── Context builder ───────────────────────────────────────────────────────────

def build_context(claim_row: pd.Series, pred_row: pd.Series) -> dict:
    """
    Merge a claim record and its prediction row into a prompt context dict.

    Args:
        claim_row: Row from current_claims.csv (pd.Series, indexed by column name).
        pred_row:  Row from the predictions DataFrame.

    Returns:
        dict ready for PROMPT_TEMPLATE.format(**ctx).
    """
    return {
        "claim_id":                   pred_row["claim_id"],
        "payer_id":                   claim_row.get("payer_id", ""),
        "payer_type":                 claim_row.get("payer_type", ""),
        "visit_type":                 claim_row.get("visit_type", ""),
        "total_billed":               float(claim_row.get("total_billed", 0)),
        "expected_payment":           float(claim_row.get("expected_payment", 0)),
        "prior_auth_required":        int(claim_row.get("prior_auth_required", 0)),
        "has_prior_auth":             int(claim_row.get("has_prior_auth", 0)),
        "is_in_network":              int(claim_row.get("is_in_network", 0)),
        "days_to_submit":             int(claim_row.get("days_to_submit", 0)),
        "missing_documentation_flag": int(claim_row.get("missing_documentation_flag", 0)),
        "eligibility_verified":       int(claim_row.get("eligibility_verified", 0)),
        "referral_required":          int(claim_row.get("referral_required", 0)),
        "referral_present":           int(claim_row.get("referral_present", 0)),
        "denial_probability":         float(pred_row["denial_probability"]),
        "top_risk_factors":           pred_row["top_risk_factors"],
    }


# ── Template fallback ─────────────────────────────────────────────────────────

def _template_explanation(ctx: dict) -> str:
    """
    Generate a deterministic explanation from the claim context.
    Used when no LLM API is available.

    Identifies the most critical issue (auth gap > referral gap > missing docs
    > eligibility > out-of-network > late filing) and builds a 3-sentence
    explanation with a concrete action.
    """
    issues = []
    actions = []

    if ctx["prior_auth_required"] == 1 and ctx["has_prior_auth"] == 0:
        issues.append("prior authorization is required but not yet on file")
        actions.append("obtain the required prior authorization from the payer")

    if ctx["referral_required"] == 1 and ctx["referral_present"] == 0:
        issues.append("a referral is required but not on file")
        actions.append("obtain and attach the required referral")

    if ctx["missing_documentation_flag"] == 1:
        issues.append("supporting documentation appears to be missing")
        actions.append("attach the missing supporting documentation")

    if ctx["eligibility_verified"] == 0:
        issues.append("patient eligibility has not been verified")
        actions.append("verify the patient's insurance coverage for the date of service")

    if ctx["is_in_network"] == 0:
        issues.append("the provider is out of network")
        actions.append("confirm whether an out-of-network exception or single-case agreement applies")

    if ctx["days_to_submit"] > 30:
        issues.append(f"the claim was submitted {ctx['days_to_submit']} days after service, "
                      "which may exceed the payer's filing window")
        actions.append("confirm the claim is still within the payer's timely filing deadline")

    # If nothing specific fires, fall back to generic
    if not issues:
        issues = ["the billed-to-expected ratio and claim profile match historical denial patterns"]
        actions = ["review the claim details against the payer's coverage policy before submitting"]

    issue_str  = issues[0].capitalize()
    action_str = actions[0].capitalize()
    extra = ""
    if len(issues) > 1:
        extra = f" The claim also shows {issues[1]}."

    return (
        f"This {ctx['payer_type']} {ctx['visit_type']} claim for "
        f"${ctx['total_billed']:,.0f} carries a model-estimated "
        f"{ctx['denial_probability']:.0%} denial risk: {issue_str}.{extra} "
        f"{action_str} before submitting this claim. "
        f"This is a risk estimate based on historical patterns — "
        f"it is not a guarantee of denial."
    )


# ── LLM caller ────────────────────────────────────────────────────────────────

def _call_anthropic(ctx: dict, model_name: str = "claude-sonnet-4-6") -> str:
    """Call the Anthropic Claude API synchronously."""
    import anthropic  # imported lazily so the module loads without the SDK
    client = anthropic.Anthropic()
    prompt = PROMPT_TEMPLATE.format(**ctx)
    response = client.messages.create(
        model=model_name,
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text.strip()


def generate_explanation(ctx: dict, provider: str = "auto") -> str:
    """
    Generate a plain-English explanation for one claim.

    Args:
        ctx:      Context dict from build_context().
        provider: "anthropic" | "template" | "auto"
                  "auto" tries Anthropic first; falls back to template.

    Returns:
        2–3 sentence explanation string.
    """
    if provider == "anthropic" or (
        provider == "auto" and os.environ.get("ANTHROPIC_API_KEY")
    ):
        try:
            return _call_anthropic(ctx)
        except Exception as e:
            print(f"[explain] API call failed ({e}), falling back to template.")

    return _template_explanation(ctx)


# ── Batch explainer ───────────────────────────────────────────────────────────

def explain_top_n(
    predictions: pd.DataFrame,
    current_claims: pd.DataFrame,
    n: int = 10,
    provider: str = "auto",
) -> pd.DataFrame:
    """
    Generate explanations for the top-n highest-risk claims and attach
    them to the predictions DataFrame.

    Also generates one low-risk example for sanity checking.

    Args:
        predictions:    Predictions DataFrame (sorted by denial_probability desc).
        current_claims: Raw current_claims.csv DataFrame.
        n:              Number of top claims to explain.
        provider:       "anthropic" | "template" | "auto"

    Returns:
        predictions DataFrame with an 'explanation' column added.
    """
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    print(f"\n[explain] LLM provider: {'anthropic' if has_key else 'none'} → "
          f"{'live API' if has_key else 'deterministic template fallback'}")

    curr_idx = current_claims.set_index("claim_id")
    predictions = predictions.copy()
    predictions["explanation"] = ""

    print(f"[explain] Generating explanations for top {n} high-risk claims ...")
    for i, (_, pred_row) in enumerate(predictions.head(n).iterrows()):
        cid      = pred_row["claim_id"]
        claim_row = curr_idx.loc[cid]
        ctx      = build_context(claim_row, pred_row)
        exp      = generate_explanation(ctx, provider=provider)
        predictions.loc[predictions["claim_id"] == cid, "explanation"] = exp
        print(f"  [{cid}]  p={pred_row['denial_probability']:.1%}  tier={pred_row['risk_tier']}")
        print(f"    {exp[:120]}...")

    # Sanity check: one low-risk claim
    low_risk = predictions[predictions["risk_tier"] == "Low"]
    if not low_risk.empty:
        low_row   = low_risk.iloc[-1]
        claim_row = curr_idx.loc[low_row["claim_id"]]
        ctx       = build_context(claim_row, low_row)
        low_exp   = generate_explanation(ctx, provider=provider)
        print(f"\n[explain] Low-risk sanity check ({low_row['claim_id']}, "
              f"p={low_row['denial_probability']:.2%}):")
        print(f"  {low_exp}")

    return predictions

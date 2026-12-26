"""
Lead Scoring Model Rollout — Monitoring, DQ Gates & A/B Sizing
Covers:
  1. Pipeline checks: schema, freshness, volume anomalies, missing values
  2. Model drift check: Population Stability Index (PSI)
  3. Safe rollout scoring wrapper (shadow mode + feature flag + fallback)
  4. Stretch requirement: A/B test sample size for 10% relative conversion lift
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize


# ---------------------------------------------------------------------------
# 1. Data Pipeline Quality Checks & Alerting Thresholds
# ---------------------------------------------------------------------------
EXPECTED_SCHEMA = {
    "lead_id": "object",
    "region": "object",
    "company_size": "float64",
    "intent_score": "float64",
    "days_since_activity": "float64",
    "updated_at": "datetime64[ns, UTC]",
}

MANDATORY_FEATURES = ["company_size", "intent_score", "days_since_activity"]


@dataclass
class Alert:
    check: str
    severity: str  # WARNING | CRITICAL
    owner: str
    message: str


def run_pipeline_checks(
    df: pd.DataFrame,
    baseline_daily_volume: float,
    now_utc: datetime | None = None,
) -> list[Alert]:
    """Validate schema, freshness, volume anomalies, and missing values."""
    alerts: list[Alert] = []
    now_utc = now_utc or datetime.now(timezone.utc)

    # A. Schema check
    actual_cols = set(df.columns)
    expected_cols = set(EXPECTED_SCHEMA.keys())
    missing_cols = expected_cols - actual_cols
    extra_cols = actual_cols - expected_cols

    if missing_cols:
        alerts.append(Alert(
            check="schema_missing_columns",
            severity="CRITICAL",
            owner="Data Engineering",
            message=f"Missing required columns: {sorted(missing_cols)}. Block load.",
        ))
    if extra_cols:
        alerts.append(Alert(
            check="schema_extra_columns",
            severity="WARNING",
            owner="Data Engineering",
            message=f"Unexpected columns detected: {sorted(extra_cols)}.",
        ))

    # B. Freshness check (> 2h warning, > 6h critical)
    if "updated_at" in df.columns and not df.empty:
        latest_ts = pd.to_datetime(df["updated_at"], utc=True).max()
        lag_hours = (now_utc - latest_ts.to_pydatetime()).total_seconds() / 3600.0
        if lag_hours > 6.0:
            alerts.append(Alert(
                check="freshness",
                severity="CRITICAL",
                owner="Data Engineering",
                message=f"Data lag is {lag_hours:.2f}h (> 6h SLA). Serve last-known-good scores.",
            ))
        elif lag_hours > 2.0:
            alerts.append(Alert(
                check="freshness",
                severity="WARNING",
                owner="Data Engineering",
                message=f"Data lag is {lag_hours:.2f}h (> 2h threshold).",
            ))

    # C. Volume anomaly check (< 0.5x or > 2.0x 14-day baseline)
    volume = len(df)
    if baseline_daily_volume > 0:
        ratio = volume / baseline_daily_volume
        if ratio < 0.5 or ratio > 2.0:
            alerts.append(Alert(
                check="volume_anomaly",
                severity="CRITICAL",
                owner="Data Engineering",
                message=f"Daily volume {volume} is {ratio:.2f}x baseline ({baseline_daily_volume:.0f}).",
            ))

    # D. Missing values check (> 5% null rate on mandatory features)
    for col in MANDATORY_FEATURES:
        if col in df.columns and len(df) > 0:
            null_rate = df[col].isna().mean()
            if null_rate > 0.05:
                alerts.append(Alert(
                    check="missing_values",
                    severity="WARNING",
                    owner="ML Platform / DE",
                    message=f"Feature '{col}' null rate is {null_rate:.1%} (> 5% threshold).",
                ))

    return alerts


# ---------------------------------------------------------------------------
# 2. Model Drift Monitoring (Population Stability Index)
# ---------------------------------------------------------------------------
def calculate_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """
    Calculate PSI between training/reference scores and current production scores.
    Rule of thumb: < 0.10 stable | 0.10–0.25 moderate drift | > 0.25 retrain trigger
    """
    breakpoints = np.quantile(expected, np.linspace(0, 1, bins + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    expected_pct = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    actual_pct = np.histogram(actual, bins=breakpoints)[0] / len(actual)

    eps = 1e-6
    expected_pct = np.clip(expected_pct, eps, None)
    actual_pct = np.clip(actual_pct, eps, None)

    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


# ---------------------------------------------------------------------------
# 3. Controlled Rollout Scoring Wrapper (Shadow / Pilot / Rollback Flag)
# ---------------------------------------------------------------------------
def assign_tier(score: float) -> str:
    if score >= 80:
        return "Hot"
    if score >= 50:
        return "Warm"
    return "Cold"


def score_leads_safely(
    df: pd.DataFrame,
    scores: np.ndarray,
    mode: str = "shadow",           # "shadow" | "pilot" | "live" | "rollback"
    pilot_region: str = "NCR",
) -> pd.DataFrame:
    """Apply feature-flagged rollout logic so CRM routing never breaks."""
    out = df.copy()
    out["lead_score"] = np.round(np.clip(scores, 0, 100), 1)
    out["score_tier"] = out["lead_score"].apply(assign_tier)

    if mode == "rollback":
        out["expose_to_crm"] = False
        out["routing_mode"] = "baseline_unscored"
    elif mode == "shadow":
        out["expose_to_crm"] = False
        out["routing_mode"] = "baseline_unscored"
    elif mode == "pilot":
        out["expose_to_crm"] = out["region"] == pilot_region
        out["routing_mode"] = np.where(
            out["expose_to_crm"], "scored_assisted", "baseline_unscored"
        )
    elif mode == "live":
        out["expose_to_crm"] = True
        out["routing_mode"] = "scored_assisted"
    else:
        raise ValueError(f"Unsupported rollout mode: {mode}")

    return out


# ---------------------------------------------------------------------------
# 4. Stretch Requirement: A/B Test Sample Size (10% Relative Lift)
# ---------------------------------------------------------------------------
def ab_sample_size(
    baseline_conversion: float = 0.10,
    relative_lift: float = 0.10,
    alpha: float = 0.05,
    power: float = 0.80,
    weekly_leads: int = 2500,
) -> dict:
    """Estimate sample size per arm and duration to detect a relative lift."""
    target_conversion = baseline_conversion * (1 + relative_lift)
    effect_size = proportion_effectsize(target_conversion, baseline_conversion)
    n_per_arm = int(np.ceil(NormalIndPower().solve_power(
        effect_size=effect_size,
        alpha=alpha,
        power=power,
        ratio=1.0,
        alternative="two-sided",
    )))
    total_leads = n_per_arm * 2
    weeks_needed = total_leads / weekly_leads if weekly_leads > 0 else float("inf")

    return {
        "baseline_conversion": baseline_conversion,
        "target_conversion": round(target_conversion, 4),
        "n_per_arm": n_per_arm,
        "total_leads": total_leads,
        "estimated_weeks": round(weeks_needed, 1),
    }


# ---------------------------------------------------------------------------
# Demo Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # Mock incoming CRM batch
    n = 1200
    sample_df = pd.DataFrame({
        "lead_id": [f"L-{i:05d}" for i in range(n)],
        "region": rng.choice(["NCR", "West", "South"], size=n),
        "company_size": rng.lognormal(3.5, 0.8, size=n),
        "intent_score": rng.uniform(0, 100, size=n),
        "days_since_activity": rng.exponential(5.0, size=n),
        "updated_at": pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=45),
    })

    print("1) Pipeline Checks:")
    alerts = run_pipeline_checks(sample_df, baseline_daily_volume=1000)
    print("   PASS — no alerts" if not alerts else alerts)

    print("\n2) Drift Check (PSI):")
    ref_scores = rng.beta(2, 3, size=5000) * 100
    prod_scores = rng.beta(2.1, 2.9, size=n) * 100
    psi = calculate_psi(ref_scores, prod_scores)
    print(f"   PSI = {psi:.4f} ({'RETRAIN' if psi > 0.25 else 'OK'})")

    print("\n3) Pilot Rollout Preview (NCR only):")
    routed = score_leads_safely(sample_df, prod_scores, mode="pilot", pilot_region="NCR")
    print(routed.groupby(["region", "routing_mode"]).size().to_string())

    print("\n4) A/B Sample Size (10% relative lift from 10% baseline):")
    print("  ", ab_sample_size(baseline_conversion=0.10, relative_lift=0.10, weekly_leads=2500))

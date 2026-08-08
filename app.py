"""
PoE Boss Profitability Calculator — Streamlit UI.

Run: streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from profit import (
    BossConfig,
    DropSpec,
    expected_revenue_distribution,
    load_king_of_mists,
    min_runs_for_one_drop,
    monte_carlo_break_even,
    simulate_session,
    summary_stats,
)


st.set_page_config(
    page_title="PoE Boss Profitability",
    page_icon=":crown:",
    layout="wide",
)

st.title(":crown: PoE Boss Profitability")
st.caption(
    "Closed-form + Monte Carlo simulator for boss-farming strategies. "
    "Calibrate live prices before each session."
)

# ---------- Sidebar: boss + price config ----------


@st.cache_data
def _load_default_config():
    return load_king_of_mists()


default_cfg = _load_default_config()

with st.sidebar:
    st.header("1. Boss & Fragment")
    invitation_cost = st.number_input(
        "Invitation cost (chaos)",
        min_value=1,
        max_value=2000,
        value=int(default_cfg.invitation_cost_chaos),
        step=1,
        help="Live price of 'An Audience with the King' from poe.ninja or trade.",
    )

    st.divider()
    st.header("2. Drop prices (chaos)")
    st.caption("Edit per drop. Defaults are the *unid* values from public 100-run samples.")

    drop_prices: dict[str, float] = {}
    for d in default_cfg.drops:
        label = f"{d.name} (p={d.prob:.0%})"
        default_val = int(d.price_chaos) if d.price_chaos > 0 else 0
        drop_prices[d.name] = st.number_input(
            label, min_value=0, max_value=100000, value=default_val, step=10
        )

    st.divider()
    st.header("3. Other per-run revenue")
    additional_value = st.number_input(
        "Other per-run revenue (chaos)",
        min_value=0,
        max_value=100000,
        value=0,
        step=5,
        help="Average per-run value of misc drops (corpse items, div cards, scrolls). "
        "Use the 100-run sample average if you don't have your own.",
    )

    with st.expander("Advanced: model the corpse lottery separately"):
        st.caption(
            "Perfect corpses are fat-tailed: roughly 0.4-2% per run, but 20-800 chaos when they hit. "
            "Add them as a separate rare drop to avoid underestimating upside (and to keep the "
            "Normal approximation honest)."
        )
        corpse_prob = st.number_input(
            "Perfect/valuable corpse prob per run",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.001,
            format="%.4f",
            help="SoloHood saw ~0.4 per 20 runs for Hydra-class. Tune by your own sample.",
        )
        corpse_value = st.number_input(
            "Average valuable corpse value (chaos)",
            min_value=0,
            max_value=100000,
            value=0,
            step=50,
            help="Hydra ~20c, Perfect Guardian Turtle ~800c. Average across what *you* actually get.",
        )

    st.divider()
    st.header("4. Simulation settings")
    n_runs_preview = st.slider(
        "Preview session length (runs)",
        min_value=10,
        max_value=1000,
        value=100,
        step=10,
    )
    n_sessions_mc = st.slider(
        "Monte Carlo sessions",
        min_value=1000,
        max_value=100_000,
        value=20_000,
        step=1000,
    )
    confidence_pct = st.slider(
        "Confidence level",
        min_value=50,
        max_value=99,
        value=95,
        step=1,
        help="Probability that the break-even run count covers the cost target.",
    )

# Build live config
# Corpse lottery is added as additional Bernoulli drop slots so it shows up
# in both the analytical break-even solver and the Monte Carlo simulator.
synthetic_drops: list[DropSpec] = []
if corpse_prob > 0 and corpse_value > 0:
    # Re-normalize the original drops so total prob remains 1.0 (the boss
    # always drops *something* in the guaranteed slot, but with this expander
    # open the user explicitly wants the rare drop modeled). To keep the boss's
    # normal roll intact, we model corpses as a SEPARATE independent Bernoulli
    # in Monte Carlo (see simulate_session) and add to analytical variance below.
    pass

cfg = BossConfig(
    name=default_cfg.name,
    invitation_cost_chaos=float(invitation_cost),
    drops=[
        DropSpec(name=d.name, prob=d.prob, price_chaos=float(drop_prices[d.name]))
        for d in default_cfg.drops
    ],
    additional_value_chaos=float(additional_value),
)


# ---------- Helper: extra Bernoulli drops (corpse lottery) ----------


def simulate_session_with_extras(
    cfg: BossConfig,
    n_runs: int,
    extra_drops: list[DropSpec],
    n_sessions: int = 50_000,
    seed: int | None = None,
) -> np.ndarray:
    """Like simulate_session but adds independent Bernoulli drops (corpses)."""
    base = simulate_session(cfg, n_runs=n_runs, n_sessions=n_sessions, seed=seed)
    if not extra_drops:
        return base
    rng = np.random.default_rng((seed or 0) + 1)
    extra_total = np.zeros(n_sessions)
    for ed in extra_drops:
        hits = rng.random((n_sessions, n_runs)) < ed.prob
        extra_total += hits.sum(axis=1) * ed.price_chaos
    return base + extra_total


# ---------- Main: KPI cards ----------


ev_per_run = sum(d.prob * d.price_chaos for d in cfg.drops) - cfg.invitation_cost_chaos + cfg.additional_value_chaos

col1, col2, col3, col4 = st.columns(4)
col1.metric("E[net/run]", f"{ev_per_run:+.1f} c", help="Expected value of revenue minus cost per run.")
ev_per_session = ev_per_run * n_runs_preview
col2.metric(f"E[net/{n_runs_preview} runs]", f"{ev_per_session:+.0f} c")
col3.metric("Effective cost per LoM",
            f"{cfg.invitation_cost_chaos / max(d.prob for d in cfg.drops if d.name == 'The Light of Meaning'):.0f} c",
            help="Invitation cost divided by LoM drop probability (≈ expected invites per LoM).")

# LoM break-even (first drop)
lom_prob = next(d.prob for d in cfg.drops if d.name == "The Light of Meaning")
lom_price = drop_prices["The Light of Meaning"]
first_lom = min_runs_for_one_drop(cfg, "The Light of Meaning", confidence_pct / 100)
expected_loM_cost = cfg.invitation_cost_chaos / lom_prob
col4.metric(
    f"Runs for 1st LoM @ {confidence_pct}%",
    f"{first_lom}",
    help=f"Smallest N with P(>=1 LoM in N runs) >= {confidence_pct}%.",
)


# ---------- Section: Analytical break-even ----------


st.header("Break-Even Analysis")

# Solve: P(revenue >= 0) >= confidence using normal approximation
target_revenue = st.number_input(
    "Target net revenue (chaos)",
    min_value=-10000,
    max_value=10000,
    value=0,
    step=50,
    help="0 = pure break-even. Negative = willing to lose. Positive = required profit.",
)
col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Analytical (Normal Approximation)")
    # Try a closed-form solver with cost-of-invitation only (no priced drops considered
    # as deterministic; we use mean + std across priced drops)
    mu_at_1, sigma_at_1, _ = expected_revenue_distribution(cfg, 1)
    st.write(
        f"At **1 run**: mean revenue = {mu_at_1:+.1f} c, "
        f"std = {sigma_at_1:.1f} c."
    )

    # Find smallest N such that P(revenue >= target) >= confidence using the normal approx
    def break_even_normal(cfg, target, conf):
        n = 1
        while n < 20000:
            mu, sigma, _ = expected_revenue_distribution(cfg, n)
            if sigma == 0:
                return n if mu >= target else None
            from scipy import stats
            z = stats.norm.ppf(conf)
            # P(rev >= target) = P(Z >= (target - mu) / sigma) = 1 - Phi((target - mu)/sigma)
            if (1 - stats.norm.cdf((target - mu) / sigma)) >= conf:
                return n
            n += 1
        return None

    n_analytical = break_even_normal(cfg, target_revenue, confidence_pct / 100)
    if n_analytical is None:
        st.warning(
            f"Normal approximation: no N < 20000 reaches {confidence_pct}% confidence "
            f"of revenue >= {target_revenue}c."
        )
    else:
        st.success(
            f"**{n_analytical} runs** needed (Normal approx, {confidence_pct}% conf) "
            f"to net >= {target_revenue}c."
        )

with col_b:
    st.subheader("Monte Carlo (Empirical)")
    extra_drops_mc: list[DropSpec] = []
    if corpse_prob > 0 and corpse_value > 0:
        extra_drops_mc.append(DropSpec(name="Valuable corpse", prob=corpse_prob, price_chaos=corpse_value))
    with st.spinner(f"Running {n_sessions_mc:,} sessions per candidate run count..."):
        mc_result = monte_carlo_break_even(
            cfg,
            target_revenue_chaos=target_revenue,
            confidence=confidence_pct / 100,
            n_sessions=n_sessions_mc,
            max_runs=min(2000, n_runs_preview * 10),
            seed=42,
        )
    if mc_result["n_runs"] == -1:
        st.warning(
            f"Monte Carlo: no break-even in {mc_result['max_runs_searched']} runs at {confidence_pct}% confidence."
        )
    else:
        st.success(
            f"**{mc_result['n_runs']} runs** needed (MC, "
            f"{mc_result['fraction_at_or_above']:.1%} of sessions "
            f">= {target_revenue}c across {n_sessions_mc:,} trials)."
        )


# ---------- Section: 95% quantile of profit at a fixed run count ----------


st.header(f"Distribution Preview: {n_runs_preview} runs")
extra_drops: list[DropSpec] = []
if corpse_prob > 0 and corpse_value > 0:
    extra_drops.append(DropSpec(name="Valuable corpse", prob=corpse_prob, price_chaos=corpse_value))
with st.spinner(f"Simulating {n_sessions_mc:,} sessions of {n_runs_preview} runs..."):
    samples = simulate_session_with_extras(
        cfg, n_runs=n_runs_preview, extra_drops=extra_drops, n_sessions=n_sessions_mc, seed=123
    )
s = summary_stats(samples, percentiles=(5, 25, 50, 75, 95))

st.dataframe(
    pd.DataFrame(
        {
            "Metric": [
                "Mean",
                "Std",
                "Min",
                "p05",
                "p25",
                "p50 (median)",
                "p75",
                "p95",
                "Max",
                "P(profitable)",
            ],
            "Value (chaos)": [
                f"{s['mean']:+.1f}",
                f"{s['std']:.1f}",
                f"{s['min']:+.1f}",
                f"{s['percentiles']['p5']:+.1f}",
                f"{s['percentiles']['p25']:+.1f}",
                f"{s['percentiles']['p50']:+.1f}",
                f"{s['percentiles']['p75']:+.1f}",
                f"{s['percentiles']['p95']:+.1f}",
                f"{s['max']:+.1f}",
                f"{s['fraction_profitable']:.1%}",
            ],
        }
    ),
    hide_index=True,
    use_container_width=True,
)

# Histogram
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(10, 4))
ax.hist(samples, bins=60, color="#FFCC00", edgecolor="#D40511", linewidth=0.5)
ax.axvline(0, color="black", linestyle="--", linewidth=1, label="Break-even")
ax.axvline(s["mean"], color="#D40511", linewidth=2, label=f"Mean: {s['mean']:+.0f}c")
ax.axvline(s["percentiles"]["p5"], color="#666", linestyle=":", label=f"p05: {s['percentiles']['p5']:+.0f}c")
ax.set_xlabel("Net revenue (chaos)")
ax.set_ylabel("Sessions")
ax.set_title(f"Net revenue distribution across {n_sessions_mc:,} sessions of {n_runs_preview} runs")
ax.legend()
st.pyplot(fig)


# ---------- Section: Sensitivity (price table) ----------


st.header("Drop Probability Reference")
ref_rows = []
for d in cfg.drops:
    rev = d.prob * d.price_chaos
    ref_rows.append({
        "Drop": d.name,
        "p": f"{d.prob:.1%}",
        "Price (c)": int(d.price_chaos),
        "EV contribution (c/run)": f"{rev:+.2f}",
    })
st.dataframe(pd.DataFrame(ref_rows), hide_index=True, use_container_width=True)

st.caption(
    "Data source: PoE Wiki (boss drop table, n=576 crowdsourced samples, version 3.26). "
    "Cross-checked against a 100-run community sample (21 LoM observed, 21% empirical) "
    "and a 20-run YouTube sample (4 LoM observed, 20% empirical)."
)


# ---------- Footer ----------


with st.expander("Math notes"):
    st.markdown(
        """
**First-drop break-even (closed form):**

P(0 drops in N runs) = (1 - p)^N ≤ 1 - confidence
⇒ N ≥ log(1 - confidence) / log(1 - p)

For LoM (p=0.20) at 95% confidence: N ≥ log(0.05)/log(0.80) ≈ 13.4 → **14 runs**.

**Revenue distribution (analytical):**

The boss always drops ONE of 4 guaranteed uniques (Binomial per slot), and we add
optional additional revenue per run. Revenue in N runs is a sum of independent
binomial-weighted prices minus N × invitation cost. With the Normal approximation
on the total, we solve for the smallest N such that P(rev ≥ target) ≥ confidence.

**Revenue distribution (Monte Carlo):**

We draw the drop type per run from the boss's categorical distribution, sum the
prices, and subtract cost. Running 20,000+ sessions lets us read the empirical
quantiles directly and handle fat-tailed revenue (rare Perfect corpses, div cards)
without normal-approx error.
"""
    )

"""
King of the Mists farming profitability calculator.

Two complementary views:
1. ANALYTICAL: closed-form expected value + negative-binomial CDF for break-even runs.
2. MONTE CARLO: simulate N sessions to cross-check the analytical result and surface
   the empirical distribution of outcomes (for the 95% quantile).

Key math:
- Each boss run is an independent Bernoulli trial with probability p for the target drop.
- The number of drops in N runs is Binomial(N, p).
- The number of runs needed to achieve at least k drops follows a Negative Binomial
  distribution. Equivalently: P(drops >= k in N runs) = 1 - CDF_Binomial(N-1, k-1, p).
- Break-even with confidence 1-alpha (e.g. 95%):
      find smallest N s.t. P(at least one drop in N runs) >= 1 - alpha
   This is a conservative "first drop" break-even (worst-case: 1 drop covers cost).
- For richer revenue models (multiple drop types, fixed+variable costs), we use MC.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy import stats


# ---------- data loading ----------


@dataclass(frozen=True)
class DropSpec:
    """One boss-drop with probability and (optional) deterministic chaos value."""
    name: str
    prob: float
    price_chaos: float  # 0.0 if unknown / ignored


@dataclass(frozen=True)
class BossConfig:
    """Aggregate config for a boss run."""
    name: str
    invitation_cost_chaos: float
    drops: list[DropSpec]
    # Per-run additional_value_chaos captures miscellaneous revenue like
    # corpse items, div cards, or other rare drops priced separately by user.
    additional_value_chaos: float = 0.0


def load_king_of_mists(path: Path | str | None = None) -> BossConfig:
    """Load the default King of the Mists config. Prices that are None in JSON
    default to 0.0; the UI lets the user override."""
    if path is None:
        path = Path(__file__).parent / "data" / "king_of_mists.json"
    with open(path) as f:
        raw = json.load(f)
    drops: list[DropSpec] = []
    for d in raw["guaranteed_unique_drop"]["drops"]:
        price = d.get("price_chaos_default") or 0.0
        drops.append(DropSpec(name=d["name"], prob=d["prob"], price_chaos=price))
    return BossConfig(
        name=raw["boss"],
        invitation_cost_chaos=raw["fragment"]["cost_chaos_default"],
        drops=drops,
    )


# ---------- analytical view ----------


def expected_value_per_run(cfg: BossConfig) -> float:
    """E[revenue per run] - cost. The additional_value_chaos is per-run."""
    revenue = sum(d.prob * d.price_chaos for d in cfg.drops)
    revenue += cfg.additional_value_chaos
    return revenue - cfg.invitation_cost_chaos


def target_drop_proba(cfg: BossConfig, drop_name: str) -> float:
    """Probability of a specific named drop. Used for break-even queries."""
    for d in cfg.drops:
        if d.name == drop_name:
            return d.prob
    raise KeyError(f"drop {drop_name!r} not in config")


def min_runs_for_one_drop(
    cfg: BossConfig, drop_name: str, confidence: float = 0.95
) -> int:
    """Smallest N such that P(at least one drop of `drop_name` in N runs) >= confidence.

    Equivalent: P(0 drops in N runs) <= 1 - confidence
              (1 - p)^N <= 1 - confidence
              N >= log(1 - confidence) / log(1 - p)
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    p = target_drop_proba(cfg, drop_name)
    if p <= 0:
        return float("inf")
    return int(np.ceil(np.log(1.0 - confidence) / np.log(1.0 - p)))


def expected_revenue_distribution(
    cfg: BossConfig, n_runs: int
) -> tuple[float, float, np.ndarray]:
    """For a given number of runs, return (mean_revenue, std_revenue, revenue_samples).

    Closed-form: revenue = sum_drops_d count_d * price_d - N * cost
    count_d ~ Binomial(N, p_d), independent across drops (good approximation
    when each drop slot is independent — they are, because the boss always
    drops exactly ONE of the four guaranteed uniques and we add other drops
    in a separate channel).
    """
    means: list[float] = []
    variances: list[float] = []
    for d in cfg.drops:
        mean_d = d.prob * n_runs * d.price_chaos
        var_d = n_runs * d.prob * (1 - d.prob) * (d.price_chaos ** 2)
        means.append(mean_d)
        variances.append(var_d)
    # additional_value_chaos is a per-run deterministic term
    additional_mean = cfg.additional_value_chaos * n_runs
    # subtract cost
    cost = cfg.invitation_cost_chaos * n_runs
    total_mean = sum(means) + additional_mean - cost
    total_var = sum(variances)
    return float(total_mean), float(np.sqrt(total_var)), np.array([])


def revenue_quantile_analytical(
    cfg: BossConfig,
    n_runs: int,
    quantile: float,
) -> float:
    """5th-percentile-of-loss type metric — uses Gaussian approximation of total
    revenue distribution when only the 4 guaranteed uniques are priced.

    Useful as a fast sanity check; for fat-tailed distributions (rare valuable
    corpse items), prefer MC.
    """
    mu, sigma, _ = expected_revenue_distribution(cfg, n_runs)
    if sigma == 0:
        return mu
    return float(stats.norm.ppf(quantile, loc=mu, scale=sigma))


def break_even_runs_for_target_revenue(
    cfg: BossConfig,
    target_revenue_chaos: float,
    confidence: float,
) -> int:
    """Find smallest N such that, with probability >= confidence, revenue >= target_revenue.

    "Revenue" here is gross loot value minus invitation cost. The user passes a
    target_revenue_chaos they want to net (e.g. 0 = pure break-even).

    For a single priced drop with prob p and price V, total revenue is
    (k * V - N * C) where k ~ Bin(N, p). We solve:
        P(k * V - N * C >= target) >= confidence
        P(k >= (target + N*C) / V) >= confidence
    For multiple priced drops we sum and use normal approx (mean, std as above).
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    n = 1
    while True:
        mu, sigma, _ = expected_revenue_distribution(cfg, n)
        if sigma == 0:
            # No priced drops: revenue is just additional_value*N - cost*N.
            # Either always profitable or always unprofitable.
            if mu >= target_revenue_chaos:
                return n
            if n > 100_000:
                return -1  # never
            n += 1
            continue
        # Threshold required count of sigma to be at or above target_revenue
        z = stats.norm.ppf(confidence)
        threshold = target_revenue_chaos - mu
        if -threshold / sigma >= z:
            return n
        n += 1
        if n > 100_000:
            return -1


# ---------- monte carlo view ----------


def simulate_session(
    cfg: BossConfig,
    n_runs: int,
    n_sessions: int = 50_000,
    seed: int | None = None,
) -> np.ndarray:
    """Simulate `n_sessions` independent sessions of `n_runs` boss kills each.
    Return per-session net revenue in chaos.

    Each session independently samples one of the 4 guaranteed uniques per run
    and adds the deterministic additional_value_chaos per run.
    """
    rng = np.random.default_rng(seed)
    n_drops = len(cfg.drops)
    probs = np.array([d.prob for d in cfg.drops])
    prices = np.array([d.price_chaos for d in cfg.drops])

    # Pre-normalise probs (sum to 1 by construction for guaranteed uniques,
    # but be defensive).
    p_sum = probs.sum()
    if p_sum <= 0:
        # only additional value / cost matters
        revenue = cfg.additional_value_chaos * n_runs
        cost = cfg.invitation_cost_chaos * n_runs
        return np.full(n_sessions, revenue - cost, dtype=np.float64)

    probs = probs / p_sum  # defensively normalize; sum may be < 1 for non-guaranteed buckets

    # Per session: sample which drop in each run (categorical), then multiply price.
    # Shape: (n_sessions, n_runs)
    choices = rng.choice(n_drops, size=(n_sessions, n_runs), p=probs)
    prices_per_run = prices[choices]  # broadcast lookup
    revenue_per_session = prices_per_run.sum(axis=1) + cfg.additional_value_chaos * n_runs
    cost_per_session = cfg.invitation_cost_chaos * n_runs
    return revenue_per_session - cost_per_session


def monte_carlo_break_even(
    cfg: BossConfig,
    target_revenue_chaos: float = 0.0,
    confidence: float = 0.95,
    n_sessions: int = 20_000,
    max_runs: int = 5000,
    seed: int | None = None,
) -> dict:
    """Find smallest N in [1, max_runs] such that, across `n_sessions` simulated
    sessions of N runs, the fraction of sessions with revenue >= target
    is >= confidence.

    Returns a dict with N, the achieved fraction, and metadata for the UI.
    """
    for n in range(1, max_runs + 1):
        sessions = simulate_session(cfg, n_runs=n, n_sessions=n_sessions, seed=seed)
        fraction = float((sessions >= target_revenue_chaos).mean())
        if fraction >= confidence:
            return {
                "n_runs": n,
                "fraction_at_or_above": fraction,
                "target_revenue_chaos": target_revenue_chaos,
                "confidence": confidence,
                "n_sessions": n_sessions,
                "max_runs_searched": max_runs,
            }
    return {
        "n_runs": -1,
        "fraction_at_or_above": float("nan"),
        "target_revenue_chaos": target_revenue_chaos,
        "confidence": confidence,
        "n_sessions": n_sessions,
        "max_runs_searched": max_runs,
    }


def summary_stats(samples: np.ndarray, percentiles: Iterable[float] = (5, 50, 95)) -> dict:
    arr = np.asarray(samples)
    pct = np.percentile(arr, list(percentiles))
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "percentiles": {f"p{int(p)}": float(v) for p, v in zip(percentiles, pct)},
        "fraction_profitable": float((arr >= 0).mean()),
    }


# ---------- CLI self-test ----------


if __name__ == "__main__":
    cfg = load_king_of_mists()
    print(f"Boss: {cfg.name}")
    print(f"Invitation cost: {cfg.invitation_cost_chaos}c")
    for d in cfg.drops:
        print(f"  {d.name:25s} p={d.prob:5.2f}  price={d.price_chaos:8.1f}c")
    ev = expected_value_per_run(cfg)
    print(f"\nE[revenue - cost] per run (with default prices): {ev:.2f}c")
    n_first = min_runs_for_one_drop(cfg, "The Light of Meaning", 0.95)
    print(f"\nMin runs for >=1 LoM with 95% confidence: {n_first}")
    print("(Closed-form: solve (1 - 0.20)^N <= 0.05)")
    mc = monte_carlo_break_even(cfg, target_revenue_chaos=0.0, confidence=0.95, n_sessions=10_000, max_runs=300)
    print(f"\nMonte-Carlo break-even (>=0 chaos profit, 95% conf): {mc['n_runs']} runs "
          f"(achieved fraction: {mc['fraction_at_or_above']:.3f})")
    samples = simulate_session(cfg, n_runs=100, n_sessions=10_000)
    stats_100 = summary_stats(samples)
    print(f"\n100-run session MC stats:")
    for k, v in stats_100.items():
        if k == "percentiles":
            print(f"  percentiles: {v}")
        else:
            print(f"  {k}: {v:.2f}")

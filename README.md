# PoE Boss Profitability Calculator

Closed-form + Monte Carlo simulator for Path of Exile boss-farming strategies. Built around "An Audience with the King" / The King in the Mists, but the calculator is configurable for any boss with a known drop table.

## What it does

For a configurable boss:

- **Expected value per run** under your live prices
- **Break-even run count** at a chosen confidence (closed-form via Negative-Binomial/CDF + Normal approximation)
- **Empirical distribution** of net revenue across thousands of simulated sessions (handles fat-tailed drops like Perfect corpses)
- **First-drop coverage** — smallest N such that P(≥ 1 LoM in N runs) ≥ your confidence

The closed-form solution and the Monte Carlo answer are surfaced side by side. If they disagree, that's usually a sign the Normal approximation is breaking down on a rare high-value drop — and the MC number is the one to trust.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Or for headless self-test:

```bash
python profit.py
```

## Defaults

| Item | Value | Source |
|---|---|---|
| LoM drop rate | 20% | PoE Wiki crowdsourced (n=576) |
| Invitation cost | 30 chaos | YouTube 20-run sample (Nov 2025) |
| LoM unid price | 650 chaos | Reddit 100-run sample (Nov 2025) |

Live numbers change league-to-league. Update the sidebar before each session.

## Data sources

- **Boss drop table:** https://www.poewiki.net/wiki/The_King_in_the_Mists (version 3.26, n=576 crowdsourced)
- **100-run empirical:** https://www.reddit.com/r/pathofexile/comments/1t9cn8x/
- **20-run empirical:** https://www.youtube.com/watch?v=aY1bHtUcPjI (SoloHood, PoE 3.27)
- **Live pricing reference:** https://pathofprofits.com/

## Files

- `app.py` — Streamlit UI
- `profit.py` — Core math (analytical + Monte Carlo)
- `data/king_of_mists.json` — Drop-table defaults

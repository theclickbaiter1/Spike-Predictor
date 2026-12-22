# Trend / momentum rotation: result (2026-12-22)

**Verdict: fails the pass bar. It does not make more money than holding SPY. It had smaller drops, for less money.**
Chosen on 2003-08 to 2020 only: V2 (20% each SPY/EFA/IEF/GLD/DBC, each in cash below its 10-month average).

Month-end signal, next-day close fill, after costs. CAGR / Sharpe / worst drop:

| | 2003-08 to 2020 | 2021 to 2026-12-21 | whole-period gap to SPY per year, 95% range |
|---|---|---|---|
| V1 SPY above 10-mo avg | 8.6% / 0.63 / -21% | 7.3% / 0.35 / -27% | -2.7 (-7.1 to +2.7) |
| **V2 five assets, own trend (chosen)** | 6.0% / 0.66 / -14% | 8.0% / 0.60 / -7% | -4.5 (-10.4 to +2.3) |
| V3 dual momentum | 8.8% / 0.54 / -34% | 10.0% / 0.50 / -21% | -1.9 (-7.2 to +3.9) |
| V4 top 2 of 5 | 9.7% / 0.69 / -24% | 12.8% / 0.71 / -18% | -0.5 (-6.6 to +6.5) |
| V5 top 1 of 5 | 6.4% / 0.38 / -31% | 18.9% / 0.79 / -33% | -1.5 (-9.1 to +7.1) |
| fixed 20% each | 7.3% / 0.59 / -35% | 9.6% / 0.62 / -16% | -3.1 (-7.5 to +1.5) |
| 60/40 | 8.6% / 0.74 / -32% | 7.3% / 0.41 / -21% | -2.7 (-5.9 to +0.8) |
| SPY held | 10.1% / 0.54 / -55% | 13.5% / 0.64 / -25% | |

- Rebalance day: V2 trailed SPY on all 22 choices of day, in both periods.
- V5's later win is gold: 2025 returned +61%, GLD held every month. Without 2025 it trails SPY (11.8% vs 12.6%).
- V2 against a plain 41% SPY / 59% T-bill mix of equal volatility: 6.5% vs 5.8%, gap range -2.2 to +3.8. Not shown to be skill.
- V2 on $1,000, later period: about $80 a year before tax, $61 after a 24% rate. SPY: $135 and $118.
- What kills it: fast drop then fast rebound (sold low, bought back higher), and long bull markets.
- V2's largest month-end-signal loss: -13.5%; -15.9% on the worst rebalance day.

Files: `PLAN.md` (written first), `fetch.py` (data), `trend.py` (everything else), `output.txt` (full tables).
The equal-volatility and "without 2025" rows were added after seeing results; they did not affect the choice.

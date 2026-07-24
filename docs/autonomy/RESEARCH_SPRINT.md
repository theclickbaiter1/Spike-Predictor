# Research sprint results

- Elapsed: **30.0 min** (350 exploration rounds)
- Techniques scored: **6112**
- Papers on disk: **9** under `docs/research/`

## What to build next (plain English)

**IMPLEMENTED** — `REQUIRE_SENTIMENT_DIRECTION_ALIGNMENT=True` in `config.py`, enforced in `predict/trade.py` (open + delayed), watchlists export `overnight_sentiment_mean`.

**Gate:** only take a signal when overnight news sentiment agrees with the trade direction (long only if sentiment > 0, short only if sentiment < 0), at probability ≥ trade threshold.

| Evidence | Result |
|---|---|
| Live history (`hist_sent_align_th055`) | **+1.31%** net EV / trade, 23 signals, **60.9%** winrate, **+33.7%** sum |
| Week CV | still positive (~+1.37%) |
| Dense search | repeatedly rediscovers **LONG + sentiment align** near threshold ~0.50–0.55 |

**Runner-up gate:** require `vol_z_score ≥ 1.5` at p≥0.55 → **+1.18%** net EV, **62.5%** precision (fewer trades: 16).

### Do **not** rush these (failed or unreliable on live history)
- Raising threshold to 0.75 / 0.80 alone → still loses
- Long-only alone → still loses
- Premarket volume ratio alone → **negative** on live history (even though holdout looks great — treat holdout as optimistic)
- Soft EV / direction-margin floor tweaks → no change

### Implementation sketch
In `predict/trade.py` signal generation / watchlist load:
1. After choosing LONG/SHORT from `p_up`/`p_down`
2. If `overnight_sentiment_mean` disagrees with direction → skip
3. Optionally also require `vol_z_score >= 1.5` as a second, stricter tier

Then re-run `scripts/autonomy/counterfactual_filters.py` + paper trade for a week.

## Auto-ranked recommendation

**`hist_sent_align_th055`** (prefer this over CV-named twin)

- Mean net EV: **+1.31%**
- Precision: **43.5%**
- Signals: **23**
- Sum signed: **+33.7%**

Holdout-only tease (not sufficient alone): `holdout_pm_vol_ge_2.0_th055` net EV **+8.4%** on n=6 — **contradicted** by live history pm-vol tests.

## Top techniques (history preferred)

| Technique | Source | N | Prec | Mean signed | Net EV | Winrate | Sum |
|---|---|---:|---:|---:|---:|---:|---:|
| `cvweek_hist_volz_ge_1.5_th055` | history_cv | 16 | 0.0% | +1.74% | +1.74% | 75.0% | +7.0% |
| `rand_pm1.0_LONG_th0.507_sent` | history_dense | 9 | 55.6% | +1.70% | +1.55% | 66.7% | +15.3% |
| `rand_pm1.0_LONG_th0.502_sent` | history_dense | 9 | 55.6% | +1.70% | +1.55% | 66.7% | +15.3% |
| `cvweek_hist_sent_align_th055` | history_cv | 23 | 0.0% | +1.37% | +1.37% | 75.0% | +5.5% |
| `hist_sent_align_th055` | history | 23 | 43.5% | +1.46% | +1.31% | 60.9% | +33.7% |
| `rand_pm1.0_BOTH_th0.503_gap_sent` | history_dense | 6 | 50.0% | +1.39% | +1.24% | 66.7% | +8.4% |
| `hist_volz_ge_1.5_th055` | history | 16 | 62.5% | +1.33% | +1.18% | 62.5% | +21.2% |
| `rand_pm1.0_LONG_th0.509_sent` | history_dense | 8 | 50.0% | +1.20% | +1.05% | 62.5% | +9.6% |
| `cvweek_hist_volz_ge_1.0_th055` | history_cv | 26 | 0.0% | +0.99% | +0.99% | 75.0% | +4.0% |
| `rand_pm1.0_LONG_th0.501_gap_sent` | history_dense | 5 | 40.0% | +1.00% | +0.85% | 60.0% | +5.0% |
| `rand_pm1.0_BOTH_th0.501_gap_sent` | history_dense | 5 | 40.0% | +1.00% | +0.85% | 60.0% | +5.0% |
| `rand_pm1.0_LONG_th0.507_gap_sent` | history_dense | 5 | 40.0% | +1.00% | +0.85% | 60.0% | +5.0% |
| `rand_pm1.0_LONG_th0.569_sent` | history_dense | 7 | 42.9% | +0.89% | +0.74% | 57.1% | +6.2% |
| `rand_pm1.0_LONG_th0.538_sent` | history_dense | 7 | 42.9% | +0.89% | +0.74% | 57.1% | +6.2% |
| `rand_pm1.0_LONG_th0.557_sent` | history_dense | 7 | 42.9% | +0.89% | +0.74% | 57.1% | +6.2% |
| `rand_pm1.0_LONG_th0.559_sent` | history_dense | 7 | 42.9% | +0.89% | +0.74% | 57.1% | +6.2% |
| `rand_pm1.0_LONG_th0.544_sent` | history_dense | 7 | 42.9% | +0.89% | +0.74% | 57.1% | +6.2% |
| `rand_pm1.0_LONG_th0.541_sent` | history_dense | 7 | 42.9% | +0.89% | +0.74% | 57.1% | +6.2% |
| `rand_pm1.0_LONG_th0.533_sent` | history_dense | 7 | 42.9% | +0.89% | +0.74% | 57.1% | +6.2% |
| `rand_pm1.0_LONG_th0.562_sent` | history_dense | 7 | 42.9% | +0.89% | +0.74% | 57.1% | +6.2% |
| `rand_pm1.0_LONG_th0.555_sent` | history_dense | 7 | 42.9% | +0.89% | +0.74% | 57.1% | +6.2% |
| `rand_pm1.0_LONG_th0.529_sent` | history_dense | 7 | 42.9% | +0.89% | +0.74% | 57.1% | +6.2% |
| `rand_pm1.0_LONG_th0.564_sent` | history_dense | 7 | 42.9% | +0.89% | +0.74% | 57.1% | +6.2% |
| `rand_pm1.0_LONG_th0.540_sent` | history_dense | 7 | 42.9% | +0.89% | +0.74% | 57.1% | +6.2% |
| `rand_pm1.0_LONG_th0.515_sent` | history_dense | 7 | 42.9% | +0.89% | +0.74% | 57.1% | +6.2% |
| `rand_pm1.0_LONG_th0.571_sent` | history_dense | 7 | 42.9% | +0.89% | +0.74% | 57.1% | +6.2% |
| `rand_pm1.0_LONG_th0.556_sent` | history_dense | 7 | 42.9% | +0.89% | +0.74% | 57.1% | +6.2% |
| `cvweek_hist_volz_ge_0.5_th055` | history_cv | 28 | 0.0% | +0.70% | +0.70% | 75.0% | +2.8% |
| `rand_pm1.0_BOTH_th0.507_sent` | history_dense | 10 | 60.0% | +0.61% | +0.46% | 60.0% | +6.1% |
| `rand_pm1.0_BOTH_th0.504_sent` | history_dense | 10 | 60.0% | +0.61% | +0.46% | 60.0% | +6.1% |

## Notes

- **History** = past validation predictions (closest to live).
- **Holdout** = last 5% of training dates with production model (optimistic).
- Prefer history-positive techniques before changing production.

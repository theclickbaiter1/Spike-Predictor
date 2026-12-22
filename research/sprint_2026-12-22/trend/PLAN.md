# Trend / momentum rotation: plan, written before any return was computed (2026-12-22)

**Who loses and why they keep paying.** Two groups. (1) Slow reactors: people and committees who
adjust to bad or good news over months, and who hold losers and sell winners. (2) People who must
hold their stock/bond mix whatever the price does, and pay to avoid sitting out rallies. The
second half is a trade, not a free lunch: the trend follower lags in choppy or fast-recovering
markets. All of this has been public since 2007-2014, so expect less than the books show.

**Honesty note.** These rules come from published work that already saw 2003-2012, and I know the
rough shape of 2020-2025 markets. So neither period is a truly unseen test. That is why the
variants are the standard published settings and none is tuned.

**Assets.** SPY, EFA (foreign stocks), IEF (7-10y Treasuries), GLD, DBC, AGG (GEM only), cash.
Before a fund existed: gold = GC=F less 0.40%/yr; commodities = PCRIX; AGG = VBMFX.
Cash = 13-week T-bill (^IRX) less 0.10%/yr fee.

**Exactly 5 variants.** Signal at the close of trading day k of the month on total-return prices,
fill at the NEXT day's close. Main case: k = last day. Averages use the last 10 monthly signals.
- V1  SPY if above its 10-month average, else cash.
- V2  20% each SPY/EFA/IEF/GLD/DBC; each slice in cash when below its own 10-month average.
- V3  Dual momentum: if SPY 12-month return > T-bills, hold the better of SPY/EFA; else AGG.
- V4  Score = mean of 3, 6, 12-month returns over the 5 assets. Hold top 2, 50% each; a slice goes
      to cash if its score is below the same T-bill score.
- V5  Same score, hold top 1 only (cash if below T-bills).

**Costs.** 0.05% per side (SPY, EFA, IEF, AGG, GLD, cash ETF), 0.10% per side DBC.

**Choice rule.** Develop: first possible month (about 2003-08) to 2020-12-31. Pick the variant with
the highest Sharpe above T-bills, averaged over all rebalance days of the month (not just the last).
Then look at 2021-01-01 onward once and report all five.

**Comparisons.** SPY held; T-bills; and the same 5 assets at a fixed 20% each rebalanced monthly
(separates "timing" from "just owning five things"), plus 60/40 SPY/IEF.

**Checks fixed now.** Every rebalance day k = 1..21; fill one day later; doubled costs; own
total-return series rebuilt from raw closes + dividends; V1 and V3 on index funds back to the
1980s/1990s as extra history (does not affect the choice).

**Pass bar.** Beats SPY on return with a 95% paired range above zero = makes more money. Otherwise
at best "smaller drops, less money", and it must also beat fixed 20% each to credit the timing.

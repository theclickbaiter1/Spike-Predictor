# Timing patterns in SPY and TLT: result (2026-12-22)

**Verdict: nothing here is shown to work. Do not trade any of it.** The one variant chosen on data to
2020 (V4, Treasury month-end) failed the pass mark in PLAN.md on 2021 to 2026-11. None of the five
earned as much as simply holding SPY.

All numbers are after 0.05% per side, dividends counted, T-bill interest when out (none for V1).
"Above cash" is the yearly return minus T-bills. Develop = 2002-09 to 2020-12, the window all five share.

| | Develop: a year / Sharpe / worst drop | Later (2021-01 to 2026-11): a year / Sharpe / worst drop | Later, above cash (95% range) | Volatility, later | Worst year, develop / later | Trades (buys + sells) a year, later | Break-even cost per side, develop / later | $1,000 earned a year later, before / after tax |
|---|---|---|---|---|---|---|---|---|
| V1 overnight SPY | -16.4% / -1.96 / -97% | -15.2% / -2.25 / -64% | -19.3% (-27.6 to -12.0) | 8.7% | -33% / -33% | 501 | 0.013% / 0.011% | -$152 / -$152 |
| V2 turn of month SPY | 3.1% / 0.29 / -18% | 4.1% / 0.13 / -9% | 1.0% (-3.1 to 5.2) | 7.2% | -9% / -2% | 24 | 0.13% / 0.09% | $41 / $31 |
| V3 bounce SPY | 2.9% / 0.35 / -15% | 7.0% / 0.78 / -7% | 3.5% (0.2 to 7.1) | 4.5% | -7% / -1% | 20 | 0.16% / 0.23% | $70 / $52 |
| **V4 Treasury month-end (chosen)** | 5.2% / 0.74 / -17% | 4.7% / 0.24 / -6% | 1.4% (-2.7 to 6.1) | 6.1% | -1% / 0% | 24 | 0.21% / 0.11% | $47 / $35 |
| V5 relay TLT then SPY | 4.3% / 0.40 / -19% | 5.4% / 0.25 / -11% | 2.3% (-3.0 to 7.8) | 9.5% | -7% / -3% | 48 | 0.12% / 0.10% | $54 / $40 |
| SPY held | 10.1% / 0.65 / -55% | 13.5% / 0.70 / -24% | 10.5% (0.5 to 19.3) | 15.0% | -37% / -18% | 0 | | $135 / $115 |
| T-bills | 1.3% | 3.4% | 0 | | | 0 | | $34 / $26 |

Break-even is the cost at which the rule only matches T-bills. Tax is a rough 25% (15% on SPY).

**Against a SPY and T-bill mix with the same time in the market, later:** V2 4.1% against 5.5%, V3 7.0% against
4.8%, V4 4.7% against 6.0%, V5 5.4% against 7.5%.

**Return above cash by block, after costs (% a year)**

| | 94-95 | 96-00 | 01-05 | 06-10 | 11-15 | 16-20 | 21-26 |
|---|---|---|---|---|---|---|---|
| V1 before costs | 3.0 | 22.0 | -1.1 | 2.9 | 7.5 | 10.2 | 5.7 |
| V1 | -22.1 | -3.6 | -26.0 | -22.1 | -17.6 | -14.9 | -19.3 |
| V2 | 3.9 | 5.9 | 2.0 | 0.5 | 0.5 | 2.9 | 1.0 |
| V3 | 2.9 | 11.3 | 1.0 | 1.9 | 2.2 | 1.2 | 3.5 |
| V4 (from 2002-09) | | | 1.1 | 3.2 | 5.8 | 4.7 | 1.4 |
| V5 (from 2002-09) | | | 3.2 | -0.2 | 4.5 | 5.7 | 2.3 |
| SPY held | 11.9 | 12.8 | -0.5 | 1.7 | 12.4 | 14.1 | 10.5 |

## Reading it
- **V1** exists before costs but needs about 500 trades a year. Even with free trading it made less than SPY held later.
- **V4** was the best in development and shrank by about two thirds. At a kinder 0.01% per side it still made
  only 2.4% above cash (-1.8 to 7.1).
- **V3 is the tempting one, and it is not a pass.** It was not the choice; its later range only just clears zero, and
  it was one of five looked at; its Sharpe edge over SPY is noise (0.08, range -0.7 to 0.9). It is in the market
  12% of the time, so on $1,000 it made about $36 a year more than T-bills, before tax.

## What kills it
V4: a jump in long rates at month-end (worst trade -4.1%, October 2008; -4.1% again in December 2022), or others
buying first. V3: a crash that starts above the 200-day average (worst trade -9.4%, August 2011; no stop).

## Not verified
- Opens before 2016 (Yahoo only; 4% of 1994-99 opens equal the prior close). From 2016 they match Alpaca SIP to 0.3 bp on average.
- Real fills. The first and last prints stand in for the auctions. In March 2020 the two sources' SPY closes differ by up to 2.8% on one day.
- Whether a small account can use these orders: one SPY share costs more than $500, and broker rules for part-shares were not checked.
- T-bill credit assumes idle cash earns the full rate. Moving into a T-bill fund and back would cost a little more.
- After the one later-period run, a trade list, cheaper costs and a V3-SPY range were computed as checks. No rule was changed.

Rerun: `python timing.py dev`, then `python timing.py all`. Prices are cached in `data/`.

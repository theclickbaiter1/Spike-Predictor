# Kalshi structural edges: result (2026-12-22)

**Verdict: nothing is proven. One lead is worth a paper test: Kalshi's liquidity rewards (V1).** It is the only
variant where someone (Kalshi) pays for something other than a better forecast. It is maker trading, so
its profit depends on what other quoting bots do, which public data cannot show.

## V1, liquidity rewards. Measured now, not backtested
- Measured: 6,615 active programmes, about $129k/day of pools; 2,171 markets fit the rule ($43k/day).
  58% already have 1,000+ contracts at the best price on both sides, so competitors are there.
- Fill cost: 15 days of real trades, every trade assumed to hit us first, inventory capped, exit at the bid.
  Average market (top 450 by reward per dollar, 287 usable), held-out days: 100 a side earns $1.87/day reward and loses $1.79/day on fills.
- Markets picked on the first 9 days, scored on the last 6:

| capital | quotes | reward/day if today's share lasts | fill loss/day | net/month, share lasts | net/month at 1/4 share | break-even share |
|---|---|---|---|---|---|---|
| $490 | 100 x 3 markets | $24.58 | -$17.50 | +$212 | -$341 | 71% |
| $3,175 | 300 x 8 | $117.36 | -$50.82 | +$1,996 | -$644 | 43% |
| $3,863 | 100 x 25 | $87.40 | -$73.16 | +$427 (range includes 0) | -$1,539 | 84% |

- Assumed, not measured: pool and share constant (reward share uses books from the END of the test window, so market
  selection has some lookahead); rivals do not react; the 6 held-out days are typical. Shares held over a 12-minute look only.
- Kills it: rivals matching our size, or a news jump. Worst mark in one market: -$170 at 300 a side in 6 days; the cap on
  loss is the whole position.

## V2-V4, selling 2-10c longshots, non-sports. Data: 2026-10-17 to 12-21 (older candles did not come back)
Return on money tied up, 95% range by event. Development to 11-25, then held out.

| | development | held out |
|---|---|---|
| V2 taker, 7 days out | +5.1% [4.4, 5.9], 73 markets / 31 events, 0 YES | -3.7% [-16.6, 5.7], 34 / 15 |
| V3 taker, 1 day out | -0.3% [-2.4, 2.0], 486 / 367 | -1.3% [-3.8, 0.8], 383 / 270 |
| V4 maker, 7 days out (chosen on development) | +12.4% [8.3, 19.4], 32 / 18, 0 YES | -10.4% [-34.0, 10.5], 16 / 8 |

The development ranges are false comfort: no longshot happened to win. V2 and V4 are too small to settle; V3 is a no.
V4 fills = later trade above our price. Money tied up about 8 days (V3: 1.6). Largest loss: the full 90-98c a contract.

## V5, event sums. 9,761 mutually exclusive events, one look
36 had YES bids summing above $1; none cleared the taker fee at the quoted size. Best sum $1.05 (-$4.94 net). $0/month.

## Baseline
Kalshi's help page says 3.65% on cash and positions: about $1.50/month on $500, $15 on $5,000.

## Deviations from PLAN.md
"At least 5c spread-safe" in V1 was garbled and not applied. V1 position limits, the 1-per-event rule and the market
ranking were set after the plan; the first scoring (no inventory limit) looked better ($169/day on $4,207) and was
replaced by the stricter one above. T-bill yield, tax and month-block resampling not done (2 months of data).
V1 charges no maker fee; 13 of the 450 candidates (CPI markets) do charge one, so their cost is understated.

## Terms relied on
- Rewards, current rules (to 2027-01-01): https://help.kalshi.com/en/articles/13823851-liquidity-incentive-program
- Rewards, amended terms filed 2026-12-15 (daily payouts, $0.01 minimum, through 2027-06-01, not before 12-31): https://www.cftc.gov/filings/orgrules/rules12152670719.pdf
- Interest: https://help.kalshi.com/en/articles/13823847-apy-on-kalshi

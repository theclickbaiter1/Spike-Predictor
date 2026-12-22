# Kalshi structural edges: plan (written 2026-12-22 about 18:14 ET, before any return was computed)

Already seen before writing: the old execution study (sports makers roughly break even at the closing
price) and the size of incentive pools. No return for any variant below had been computed.

Who is on the losing side, and why they keep paying
- Incentives: Kalshi itself pays people to keep quotes in thin markets. It is a marketing cost.
- Longshots: people buying 2-10c lottery tickets for fun or as a hedge; the seller must tie up 90-98c.
- Event sums: slow quotes in one leg of a many-outcome event.

Exact variants (5, none added later)
- V1 LIP: rest orders on both sides at the best price in markets with an active liquidity programme.
  Two-sided yes+no at best bid, at most 20% of capital a market, end date >= 14 days, at least 5c spread-safe
  mid 10-90c. Income = programme pool x our share of the live order-book score. Loss = being filled before
  the price moves (from trade history of the same markets, assumed fill model stated).
- V2 Longshot taker: non-sports, buy NO by crossing the spread when YES bid is 2-10c, 7 days before
  the scheduled close; hold to settlement. Real NO ask and real fee.
- V3 Longshot taker, same at 1 day before the scheduled close.
- V4 Longshot maker: same signal as V2, but rest a NO bid one cent better than/at the best NO bid; counted as
  filled only when later traded prices go through our price. Held to settlement.
- V5 Event sums: in mutually exclusive events, buy NO on every leg when sum(YES bids) > $1 + all taker fees
  (safe even if the list is not exhaustive). Size = smallest quoted leg. Live books only, read repeatedly.
Baseline: Kalshi interest on idle cash, and T-bills.

Split: V2-V4 on settled markets, first 60% by scheduled time = development, last 40% = held out. Choose one of V2-V4 on development by the
95% lower bound of return per dollar (clustered by event). V1 and V5 have no history of order books, so they cannot be
split or proven; they are live measurements only, and their unknowns are listed.

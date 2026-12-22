# Timing patterns in index ETFs: plan, written before any return was computed (2026-12-22)

## Who loses, and why they would keep paying
- **Overnight:** day traders and market makers who do not want to carry risk overnight sell at the close
  and buy back at the open. They pay to avoid gap risk. Trading costs should eat most of what is left.
- **Turn of the month:** salary, pension and fund money arrives on fixed dates and is invested whatever
  the price; funds that need month-end cash sell a few days earlier.
- **Bounce:** people forced out by losses, margin or volatility limits sell in a hurry; the buyer is paid
  for stepping in. The 200-day filter avoids doing this in long bear markets.
- **Treasury month-end:** bond index funds must buy longer bonds at the month-end index rebalance,
  whatever the price. They follow the index and do not mind the cost.

## Exactly five variants
"Day -1" is the last trading day of a month, "day +1" the first of the next. The calendar is known ahead,
so V1, V2, V4 and V5 use no price as a signal and may fill at the close (a market-on-close order).
1. **V1 overnight SPY:** buy every close, sell the next open. No interest credit (cash is only idle in the day).
2. **V2 turn of month SPY:** buy at the close of day -2, sell at the close of day +3 (four days held). Else T-bills.
3. **V3 bounce SPY:** after a close above its 200-day average with 2-day RSI (Wilder) below 10, buy the next
   open. After the first close above the 5-day average, sell the next open. Else T-bills.
4. **V4 Treasury month-end TLT:** buy at the close of day -6, sell at the close of day -1 (last five days). Else T-bills.
5. **V5 relay:** TLT from the close of day -6 to the close of day -2, then SPY to the close of day +3. Else T-bills.
QQQ and IWM are not tested: they would be extra tries at the same ideas.

## Rules fixed now
- Develop: start of data to 2020-12-31. Later: 2021-01-01 to 2026-11-30 (last whole month).
- **Choice:** highest Sharpe above cash after costs, on the window all five share (TLT starts July 2002), to 2020-12-31.
- Cost 0.05% of the traded amount per side, on every buy and sell. V5's switch is two sides.
- Dividends go to whoever held at the close before the ex-date. T-bills: FRED 3-month rate.
- Compare with SPY buy and hold, cash, and a SPY/T-bill mix with the same share of time in the market.
- 95% range: 5,000 resamples in blocks of six months. Rough tax: 25% short-term, 15% on SPY held.
- Yahoo prices; opens checked against Alpaca SIP from 2016, and V1/V3 re-run on SIP opens where they exist.
- **Pass mark for the chosen one:** later-period range for its return above cash excludes zero, AND its later
  Sharpe beats SPY's. Anything less is "not shown to work".

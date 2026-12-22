# Volatility premium: plan, written before any return was computed (2026-12-22)

**Who pays, and why they keep paying.** Funds, pensions and dealers buy index options and VIX
futures as insurance against crashes. They accept losing on average, as homeowners do, because
the payout arrives when they need it most. The seller is paid for holding crash risk. So this is
expected to be pay for risk, not free money: the test is whether it pays MORE per unit of risk
than plain SPY. Variants 4 and 5 are risk switches, not insurance selling: they work only if
high volatility is not matched by higher returns.

Checked before writing: only which files exist, their dates and row counts.

## The 5 variants (fixed)

1. **PUT**: hold the Cboe PutWrite index, less 0.50% a year (fund fee and slippage). From 1996-08.
2. **BXM**: hold the Cboe BuyWrite index, less 0.50% a year. From 2002-03.
3. **SHORTVOL**: 20% of the account short short-term VIX futures while VIX < VIX3M, else none.
   Vehicle SVXY: weight 20% through 2018-02-27 (a -1x fund), 40% after (a -0.5x fund). Rest at
   the T-bill rate less 0.14%. Reset to target on each switch and each month's first day.
   0.10% per side. From 2011-10 (SVXY's launch).
   *XIV rule:* if the position is on at the close of 2018-02-05, it is wiped by 95.7% that night
   (XIV: $99 market price, $4.22 indicative value), and not SVXY's smaller loss. If the switch
   happened to be off, that is luck: report the run with it forced on as well, and judge by that.
4. **VOLTARGET**: SPY weight = min(1, 12% / SPY's last-21-day volatility), rest T-bills. Checked
   daily, traded only if the weight is off by more than 10 points. 0.05% per side. From 1993.
5. **SWITCH**: SPY while VIX < VIX3M, else T-bills. 0.05% per side. From 2007-12 (VIX3M was
   published from 2007-11; earlier values are backfilled, so they are not used).

Signals use the close; trades fill at the NEXT day's open. Index variants 1 and 2 are bought once.

## Judging

- Develop: start to 2020-12-31. Held back: 2021-01-01 to 2026-12-21, looked at once.
- **Pick** the variant with the largest (its Sharpe minus SPY's Sharpe over its own development
  dates). It must also have a worst drop no deeper than SPY's. SHORTVOL is judged with XIV's loss.
- **It passes** only if, held back, its Sharpe beats SPY's AND its excess over an SPY/T-bill mix of
  equal beta (monthly regression) is above 0 with a 95% range that excludes 0. Anything else fails.
- 95% ranges: 5,000 resamples of 6-month blocks. Tax: 30% short-term for the variants, 20%
  long-term for SPY, 30% on T-bill interest; rough, applied to the yearly return.

## Not variants, only checks (cannot be picked)

- Real funds against the indexes: PBP (BXM), WTPI (formerly PUTW, PUT until its strategy changed).
- Whether an account of $500 to $5,000 can sell even one option contract.
- SHORTVOL with a -1x fund at 100% of the account: what 2018-02-05 does to it.

## Known gap, before starting

No short-VIX data covers 2008: Cboe's old futures files are refused (403) and SVXY starts 2011-10.

## Log

- After the development run, before the held-back run: Yahoo's PUT series was wrong on 95 days
  (a false -28.4% on 2020-03-16; Cboe's own file gives -11.5%). Cboe's file is now used from
  2007-01-03 and Yahoo only before. No variant or rule changed.
- **Pick from development data: 5 SWITCH** (Sharpe 0.72 against SPY's 0.52, drop -32.7% against
  -53.9%). Already weak: its alpha was +3.3% a year with a 95% range of -2.4% to +8.7%.
- SHORTVOL on 2018-02-05: the switch was off by 0.28 VIX points (17.31 against 17.03 on Friday
  2018-02-02), and it sold at Monday's open, hours before the wipe-out. That was luck.

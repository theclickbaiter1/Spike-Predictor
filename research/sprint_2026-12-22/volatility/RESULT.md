# Getting paid for crash insurance: result (2026-12-22)

**Verdict: fails. None of the 5 variants passes, and the one picked reliably lost to SPY in
the later data.** The rules are in `PLAN.md`; every number is in `output.txt`.

After costs, before tax. "Extra" is the yearly return above an SPY/T-bill mix with the same
market exposure. Brackets are 95% ranges. SPY is over the same dates as each variant.

| | period | yearly (SPY) | volatility | Sharpe (SPY) | worst drop (SPY) | extra |
|---|---|---|---|---|---|---|
| 1 PUT index | 1996-2020 | 7.4% (9.3%) | 13.4% | 0.45 (0.45) | -37% (-55%) | +0.9% [-1.6, 3.5] |
| | 2021-26 | 9.8% (13.4%) | 10.8% | 0.62 (0.63) | -16% (-25%) | +1.6% [-2.5, 5.1] |
| 2 BXM index | 2002-2020 | 4.5% (8.5%) | 14.4% | 0.29 (0.45) | -41% (-55%) | -1.6% [-4.2, 1.0] |
| | 2021-26 | 8.8% (13.4%) | 11.3% | 0.51 (0.63) | -18% (-25%) | +0.3% [-3.9, 4.7] |
| 3 SHORTVOL, as traded | 2011-2020 | 9.8% (16.0%) | 11.8% | 0.80 (0.93) | -13% (-34%) | +2.0% [-3.2, 6.6] |
| 3 SHORTVOL, held into XIV's loss | 2011-2020 | 7.6% (16.0%) | 12.6% | 0.60 (0.93) | -27% (-34%) | -0.5% [-9.7, 6.2] |
| | 2021-26 | 7.7% (13.4%) | 13.3% | 0.37 (0.63) | -17% (-25%) | -0.8% [-8.6, 6.6] |
| 4 VOLTARGET | 1993-2020 | 8.1% (10.0%) | 11.6% | 0.53 (0.47) | -36% (-55%) | +0.8% [-0.8, 2.5] |
| | 2021-26 | 10.8% (13.4%) | 12.1% | 0.64 (0.63) | -14% (-25%) | 0.0% [-2.8, 2.4] |
| **5 SWITCH (picked)** | 2007-2020 | 10.1% (9.6%) | 13.8% | 0.72 (0.52) | -33% (-54%) | +3.3% [-2.4, 8.9] |
| | 2021-26 | 8.6% (13.4%) | 15.2% | 0.40 (0.63) | -30% (-25%) | **-4.0% [-7.9, -0.2]** |

Yearly profit on $1,000 in 2021-26, before / after rough tax: PUT $98/$69, BXM $88/$61, SHORTVOL
$77/$54, VOLTARGET $108/$76, SWITCH $86/$60, **SPY held $134/$107**. T-bills: about $34/$24.

## What it means

- SWITCH's record came from 2008. In 2022 it lost 25.5% against SPY's 18.2%.
- PUT is an honest risk/return match for SPY with smaller swings, not extra money. Real funds did worse
  than the indexes suggest before 2021: PBP's extra was -3.1% [-6.6, -0.1] and XYLD's -4.1% [-8.1, -0.4].
- VOLTARGET does what it says (smaller drops). An SPY/T-bill mix does the same with no script.

## Largest losses

- **XIV, 2018-02-05: -95.7%** overnight. With the whole account in it, $1,000 became about $43.
- SHORTVOL at 20% missed it by luck: VIX was above VIX3M by 0.28 points that Friday. Held through,
  it lost 12.7% on the last day and 17.8% over two days: $1,000 became about $822.
- After 2018 its worst day was -7.7% (2024-08-05). SVIX, today's -1x fund, lost 38.9% that day.
- PUT's worst day was -11.5% and BXM's -12.2% (both 2020-03-16), as bad as SPY's -10.9%.

**What kills it:** an overnight VIX jump, faster than a once-a-day switch.

**Options directly:** one cash-secured SPY put at the money needs about $73,000 (SPY $731), so a
$500 to $5,000 account cannot run this itself. Only funds fit.

## Not checked

- Real option bid/ask: Cboe's quotes were refused (403). Small put spreads were not tested.
- 2008 for SHORTVOL: no data. Its record starts in 2011 and flatters it.
- PUT before 2007 is Yahoo's copy, and Yahoo had 95 wrong days after 2007 against Cboe's file.
- Index fees and slippage are an assumed 0.50% a year. Tax rates are rough. Opening prices are
  Yahoo's; a real fill may differ. XIV's loss uses reported figures ($99 price, $4.22 value).
- 2021-26 is under 6 years, so small edges cannot be ruled out, only not shown.

Rerun: `sh fetch.sh`, then `python run.py --held`.

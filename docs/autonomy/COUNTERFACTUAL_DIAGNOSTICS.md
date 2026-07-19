# Counterfactual filter diagnostics

Simulates autonomy proposals **as if implemented** on historical validation predictions (and walk-forward holdout). Production config was not changed.

## Headline (history replay)

| Scenario | Signals | Precision | Mean signed | Net EV proxy | Winrate | Sum signed |
|---|---:|---:|---:|---:|---:|---:|
| Current production-like (0.75 / margin 0.18 / no long-only / soft EV 0.0025) | 21 | 61.9% | -2.06% | -2.21% | 38.1% | -43.36% |
| Proposal: SKIP_SHORTS only (ΔEV -1.10pp) | 14 | 71.4% | -3.16% | -3.31% | 21.4% | -44.27% |
| Proposal: MIN_TRADE_THRESHOLD=0.80 (ΔEV -1.65pp) | 9 | 44.4% | -3.72% | -3.87% | 22.2% | -33.47% |
| Proposal: EV_MIN_EDGE=0.004 (soft where no magnitude) (ΔEV +0.00pp) | 21 | 61.9% | -2.06% | -2.21% | 38.1% | -43.36% |
| Proposal: DIRECTION_MARGIN_MIN=0.25 (ΔEV +0.00pp) | 21 | 61.9% | -2.06% | -2.21% | 38.1% | -43.36% |
| Proposal: DIRECTION_MARGIN_MIN=0.30 (ΔEV +0.00pp) | 21 | 61.9% | -2.06% | -2.21% | 38.1% | -43.36% |
| Combo: long-only + threshold 0.80 (ΔEV -3.01pp) | 6 | 50.0% | -5.07% | -5.22% | 0.0% | -30.45% |
| Combo: long-only + 0.80 + margin 0.25 + EV 0.004 (ΔEV -3.01pp) | 6 | 50.0% | -5.07% | -5.22% | 0.0% | -30.45% |
| EV gate HARD (watchlist days only) edge≥0.004 + long-only + 0.75 | 0 | — | — | — | — | — |

## Top grid cells (by net EV proxy, min 3 signals)

| thresh | margin | EV floor | long-only | N | prec | net EV | sum |
|---:|---:|---:|---|---:|---:|---:|---:|
| 0.75 | 0.18 | 0.0025 | False | 21 | 61.9% | -2.21% | -43.36% |
| 0.75 | 0.18 | 0.004 | False | 21 | 61.9% | -2.21% | -43.36% |
| 0.75 | 0.25 | 0.0025 | False | 21 | 61.9% | -2.21% | -43.36% |
| 0.75 | 0.25 | 0.004 | False | 21 | 61.9% | -2.21% | -43.36% |
| 0.75 | 0.3 | 0.0025 | False | 21 | 61.9% | -2.21% | -43.36% |
| 0.75 | 0.3 | 0.004 | False | 21 | 61.9% | -2.21% | -43.36% |
| 0.75 | 0.18 | 0.0025 | True | 14 | 71.4% | -3.31% | -44.27% |
| 0.75 | 0.18 | 0.004 | True | 14 | 71.4% | -3.31% | -44.27% |
| 0.75 | 0.25 | 0.0025 | True | 14 | 71.4% | -3.31% | -44.27% |
| 0.75 | 0.25 | 0.004 | True | 14 | 71.4% | -3.31% | -44.27% |
| 0.75 | 0.3 | 0.0025 | True | 14 | 71.4% | -3.31% | -44.27% |
| 0.75 | 0.3 | 0.004 | True | 14 | 71.4% | -3.31% | -44.27% |

## Walk-forward holdout (last 5% of dates)

- Holdout days: **24**
- Library OOS precision @0.75: **0.5144230769230769**

| Scenario | Signals | Precision | Mean signed | Net EV | Winrate |
|---|---:|---:|---:|---:|---:|
| holdout_baseline_075 | 198 | 47.5% | +3.86% | +3.71% | 81.8% |
| holdout_long_only_075 | 119 | 53.8% | +3.73% | +3.58% | 79.0% |
| holdout_thresh_080 | 187 | 45.5% | +3.97% | +3.82% | 81.8% |
| holdout_margin_025 | 198 | 47.5% | +3.86% | +3.71% | 81.8% |
| holdout_combo_long_080 | 113 | 52.2% | +3.86% | +3.71% | 79.6% |
| holdout_combo_strict | 113 | 52.2% | +3.86% | +3.71% | 79.6% |
| holdout_baseline_055 | 261 | 59.4% | +3.12% | +2.97% | 75.9% |
| holdout_long_only_055 | 162 | 64.8% | +2.91% | +2.76% | 73.5% |

## Notes

- Direction sign is recomputed from `p_up` vs `p_down` (not production `pred_class`).
- EV edge uses watchlist `expected_signed_return` when present; older history days lack it so soft EV gates barely change the full sample.
- Sample sizes at ≥0.75 are small — treat deltas as directional, not definitive.
- Liquidity-feature proposal was **not** simulated (needs new features + retrain).

## Long vs short split (history)

### Threshold ≥ 0.55

| Side | N | Prec | Mean signed | Net EV | Winrate | Sum |
|---|---:|---:|---:|---:|---:|---:|
| both | 144 | 40.3% | -0.75% | -0.90% | 44.4% | -108.14% |
| long | 95 | 46.3% | -0.63% | -0.78% | 44.2% | -59.82% |
| short | 49 | 28.6% | -0.99% | -1.14% | 44.9% | -48.33% |

### Threshold ≥ 0.65

| Side | N | Prec | Mean signed | Net EV | Winrate | Sum |
|---|---:|---:|---:|---:|---:|---:|
| both | 67 | 47.8% | -1.74% | -1.89% | 38.8% | -116.49% |
| long | 46 | 52.2% | -1.77% | -1.92% | 37.0% | -81.50% |
| short | 21 | 38.1% | -1.67% | -1.82% | 42.9% | -34.99% |

### Threshold ≥ 0.75

| Side | N | Prec | Mean signed | Net EV | Winrate | Sum |
|---|---:|---:|---:|---:|---:|---:|
| both | 21 | 61.9% | -2.06% | -2.21% | 38.1% | -43.36% |
| long | 14 | 71.4% | -3.16% | -3.31% | 21.4% | -44.27% |
| short | 7 | 42.9% | +0.13% | -0.02% | 71.4% | +0.91% |

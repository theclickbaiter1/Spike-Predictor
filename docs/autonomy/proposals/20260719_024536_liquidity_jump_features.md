# Proposal: Add liquidity-based jump-arrival features (paper 1912.07165)

- Hypothesis id: `liquidity_jump_features`
- Generated: `2026-07-19T06:45:36.771843+00:00`
- Status: **PROPOSE ONLY — do not deploy without human approval**

## Rationale
Kong et al. find liquidity + technical indicators predict jump arrival/direction; RF strongest. Map to Alpaca-available proxies first.

## Params
```json
{
  "features": [
    "spread_widen_z",
    "depth_imbalance",
    "amihud_illiq_5m",
    "volume_surprise_vs_tod"
  ],
  "paper": "docs/research/predicting-intraday-jumps-in-stock-prices-using-liquidity-measures-and-technical.md"
}
```

## Gate results
```json
{
  "ok": true,
  "holdout_precision": 0.5144230769230769,
  "holdout_signal_pnl": 0.037261713091858564,
  "threshold": 0.75,
  "gates": {
    "precision_min": 0.4,
    "pnl_min": 0.0
  }
}
```

## Baseline snapshot
```json
{
  "threshold": 0.75,
  "n_validation_days": 30,
  "mean_spike_precision": 0.2789957145602307,
  "mean_direction_accuracy": 0.35146021249282117,
  "mean_long_signal_return": 0.0010760676983297818,
  "mean_short_signal_return": -0.0033489846164759638,
  "trade_tier": {
    "signals": 7,
    "days": 3,
    "precision": 0.14285714285714285,
    "direction_accuracy_on_spikes": 0.0,
    "mean_signed_return": -0.007005996255502744,
    "mean_net_ev_proxy": -0.008505996255502747,
    "winrate": 0.5714285714285714,
    "sum_signed_return": -0.04904197378851921
  },
  "placed_trades": {
    "n": 17,
    "mean_signed_return": -0.004747188908506417,
    "mean_net_ev_proxy": -0.006247188908506418,
    "winrate": 0.47058823529411764,
    "sum_signed_return": -0.0807022114446091
  }
}
```

## Acceptance criteria
1. Holdout trade precision ≥ 40%
2. Holdout mean signed return (EV proxy) ≥ 0
3. Human review of diffs + paper notes (if research-backed)
4. Paper-trading only if approved; never auto-merge to production artifact

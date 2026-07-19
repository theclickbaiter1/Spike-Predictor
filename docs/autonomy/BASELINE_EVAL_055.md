# Baseline historical evaluation

- Validation days: **30**
- Mean spike precision (all predicted spikes): **27.9%**
- Mean direction accuracy: **35.1%**
- Mean long signal return: **+0.108%**
- Mean short signal return: **-0.335%**

## Trade tier @ threshold 0.55

- Signals: **58** across **8** days
- Precision: **15.5%**
- Direction accuracy on true spikes: **11.1%**
- Mean signed return: **-0.873%**
- Mean net EV proxy (after 0.15% costs): **-1.023%**
- Winrate: **41.4%**

## Placed paper trades (from trade logs)

- Trades with realized open→close returns: **17**
- Mean signed return: **-0.475%**
- Mean net EV proxy: **-0.625%**
- Winrate: **47.1%**
- Sum signed returns (equal-weight): **-8.07%**

## Autonomy gates (defaults)

- Accept a candidate only if holdout trade precision ≥ 40% **and** mean net EV proxy ≥ 0.
- Never auto-deploy; write `output/autonomy/proposals/…` and open a PR for review.

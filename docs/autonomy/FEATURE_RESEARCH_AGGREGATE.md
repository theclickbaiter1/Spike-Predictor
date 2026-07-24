# Feature research aggregate (2026-07-19)

Sources: [Sentiment](984b5daa-ea41-4db3-a584-fb37bbe588d7), [Technical](18ea48e8-b242-42e4-91cd-bc22bd99487b), [Macro](6cfd9334-4c6e-4e13-9214-e26aa6010ca2), [Calendar](4d8db124-e541-4f90-947a-f6067f88a08d), [Stat-mech](528565bb-cd5c-43fc-8715-225ba30eb3aa).

## Wave 1 — IMPLEMENTED
1. Lag `rsi_14` / `ema_10` / `realized_vol_20d` / `avg_volume_10d` off day-T (`features.py`)
2. Earnings skip uses `days_to_next_earnings` (not misnamed days-since); calendar computes both
3. `has_overnight_news` + NaN sentiment when no headlines; alignment gate requires news

**Requires:** `python predict/spike_detector.py --retrain --force` (feature count + leakage shift)

## Wave 2 — next (gates / small)
- `vol_z_score ≥ 1.5` trade tier
- Soften VIX≥25 hard skip vs `vix_regime`
- Sentiment `|sent|≥ε` magnitude floor
- Ablate stacking SECTOR / GAP / SENT agreement gates

## Wave 3 — retrain hygiene
- Collapse collinear macros / drop decorative stat-mech from XGB
- Fix live `sentiment_entropy` / susceptibility train≠serve
- Drop `is_monday`/`is_friday`; fix/drop zero `revenue_surprise_last`
- True ET overnight news window; true PM volume train/serve align
- `close_vs_ema10_pct`; gap/vol surprise feature

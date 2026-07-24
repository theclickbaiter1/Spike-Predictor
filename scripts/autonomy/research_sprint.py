#!/usr/bin/env python3
"""
research_sprint.py — Unattended improvement-technique battery.

Runs until --minutes elapse (default 30). Continuously evaluates candidate
techniques on hist_eval (+ watchlists) and walk-forward holdout. Optionally
ingests research papers. Writes incremental JSON/MD so progress survives kill.

Does NOT mutate production config or deploy models.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from config import EV_COST_BUFFER, FEATURE_COLUMNS, TRAINING_DATA_PATH

OUT_DIR = ROOT / "output" / "autonomy" / "research_sprint"
MD_PATH = ROOT / "docs" / "autonomy" / "RESEARCH_SPRINT.md"
STATE_PATH = OUT_DIR / "sprint_state.json"


def _now() -> float:
    return time.time()


def score(sel: pd.DataFrame) -> dict:
    if sel is None or len(sel) == 0:
        return {
            "signals": 0,
            "days": 0,
            "precision": None,
            "mean_signed": None,
            "mean_net_ev": None,
            "winrate": None,
            "sum_signed": None,
        }
    spike = sel["actual_class"].astype(str) != "FLAT"
    signed = sel["signed_return"].to_numpy(float)
    return {
        "signals": int(len(sel)),
        "days": int(sel["date"].nunique()) if "date" in sel.columns else None,
        "precision": float(spike.mean()),
        "mean_signed": float(signed.mean()),
        "mean_net_ev": float((signed - EV_COST_BUFFER).mean()),
        "winrate": float((signed > 0).mean()),
        "sum_signed": float(signed.sum()),
    }


def load_hist_panel(hist_dir: Path) -> pd.DataFrame:
    merged = hist_dir / "merged_history.csv"
    if merged.exists():
        hist = pd.read_csv(merged)
    else:
        frames = [pd.read_csv(p) for p in sorted(hist_dir.glob("v_*/**/history.csv"))]
        hist = pd.concat(frames, ignore_index=True)
    hist = hist.drop_duplicates(subset=["date", "ticker"])

    # VIX by day from metrics
    mframes = []
    mm = hist_dir / "merged_metrics.csv"
    if mm.exists():
        mframes.append(pd.read_csv(mm))
    for p in sorted(hist_dir.glob("v_*/**/metrics.csv")):
        try:
            mframes.append(pd.read_csv(p))
        except Exception:
            pass
    if mframes:
        metrics = pd.concat(mframes, ignore_index=True)
        if "date" in metrics.columns and "vix" in metrics.columns:
            vix = metrics[["date", "vix"]].drop_duplicates("date")
            hist = hist.merge(vix, on="date", how="left")

    # Watchlists
    wframes = []
    for p in sorted(hist_dir.rglob("watchlist_*.csv")):
        try:
            w = pd.read_csv(p)
            if "date" not in w.columns:
                w["date"] = p.stem.split("_", 1)[1]
            wframes.append(w)
        except Exception:
            continue
    if wframes:
        wl = pd.concat(wframes, ignore_index=True)
        cols = [
            c
            for c in (
                "date",
                "ticker",
                "expected_signed_return",
                "expected_value",
                "expected_abs_return",
                "coupling_alignment",
                "gap_sentiment_agreement",
                "days_to_earnings",
                "is_earnings_day",
                "top_signal",
                "calibrator_bypassed",
                "vix",
                "tier",
            )
            if c in wl.columns
        ]
        wl = wl[cols].drop_duplicates(["date", "ticker"])
        if "vix" in hist.columns and "vix" in wl.columns:
            wl = wl.rename(columns={"vix": "vix_wl"})
        hist = hist.merge(wl, on=["date", "ticker"], how="left")
        if "vix_wl" in hist.columns:
            hist["vix"] = hist["vix"].fillna(hist["vix_wl"])
            hist = hist.drop(columns=["vix_wl"])

    # Join training features (premarket/vol/sentiment) onto validation history
    if TRAINING_DATA_PATH.exists():
        try:
            train = pd.read_parquet(TRAINING_DATA_PATH)
            feat_cols = [
                c
                for c in (
                    "premarket_volume_ratio",
                    "premarket_gap_pct",
                    "overnight_gap",
                    "vol_z_score",
                    "overnight_sentiment_mean",
                    "realized_vol_20d",
                    "avg_volume_10d",
                    "coupling_alignment",
                    "gap_sentiment_agreement",
                )
                if c in train.columns
            ]
            if "_ticker" in train.columns and feat_cols:
                t = train.reset_index()
                date_col = "Date" if "Date" in t.columns else t.columns[0]
                t["date"] = pd.to_datetime(t[date_col]).dt.strftime("%Y-%m-%d")
                t["ticker"] = t["_ticker"]
                keep = ["date", "ticker"] + [
                    c for c in feat_cols if c not in hist.columns or hist[c].isna().all()
                ]
                # Always bring feat cols with prefix if conflict
                rename = {}
                for c in feat_cols:
                    if c in hist.columns and hist[c].notna().any():
                        rename[c] = f"tr_{c}"
                t2 = t[["date", "ticker"] + feat_cols].drop_duplicates(["date", "ticker"])
                if rename:
                    t2 = t2.rename(columns=rename)
                hist = hist.merge(t2, on=["date", "ticker"], how="left")
                print(f"[sprint] joined training features onto history ({len(feat_cols)} cols)")
        except Exception as e:
            print(f"[sprint] training-feature join skipped: {e}")

    p_trade = hist["p_spike_trade"] if "p_spike_trade" in hist.columns else np.nan
    hist["p"] = pd.Series(p_trade).where(pd.Series(p_trade).notna() & (pd.Series(p_trade) > 0), hist["p_spike"])
    hist["direction"] = np.where(hist["p_up"] >= hist["p_down"], "LONG", "SHORT")
    hist["signed_return"] = hist["actual_return"].astype(float) * np.where(
        hist["direction"] == "LONG", 1.0, -1.0
    )
    hist["dir_margin"] = np.where(hist["p"] > 0, np.maximum(hist["p_up"], hist["p_down"]) / hist["p"], 0.0)
    hist["p_dir"] = np.maximum(hist["p_up"], hist["p_down"])
    return hist


def technique_catalog(df: pd.DataFrame) -> list[tuple[str, callable]]:
    """Return (name, filter_fn) where filter_fn(df)->subset."""

    def base_mask(th=0.75, margin=0.18):
        return (df["p"] >= th) & (df["dir_margin"] >= margin)

    techs: list[tuple[str, callable]] = []

    # Baselines / thresholds
    for th in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85):
        techs.append((f"threshold_only_{th:.2f}", lambda d, th=th: d[d["p"] >= th]))

    # Long/short asymmetric
    techs.append(
        (
            "asym_long70_short80",
            lambda d: d[
                ((d["direction"] == "LONG") & (d["p"] >= 0.70))
                | ((d["direction"] == "SHORT") & (d["p"] >= 0.80))
            ],
        )
    )
    techs.append(
        (
            "asym_long80_short70",
            lambda d: d[
                ((d["direction"] == "LONG") & (d["p"] >= 0.80))
                | ((d["direction"] == "SHORT") & (d["p"] >= 0.70))
            ],
        )
    )
    techs.append(
        (
            "short_only_075",
            lambda d: d[(d["p"] >= 0.75) & (d["direction"] == "SHORT")],
        )
    )
    techs.append(
        (
            "long_only_075",
            lambda d: d[(d["p"] >= 0.75) & (d["direction"] == "LONG")],
        )
    )
    techs.append(
        (
            "short_only_055",
            lambda d: d[(d["p"] >= 0.55) & (d["direction"] == "SHORT")],
        )
    )
    techs.append(
        (
            "long_only_055",
            lambda d: d[(d["p"] >= 0.55) & (d["direction"] == "LONG")],
        )
    )

    # Direction confidence
    for m in (0.20, 0.30, 0.40, 0.50, 0.60):
        techs.append(
            (
                f"margin_{m:.2f}_th075",
                lambda d, m=m: d[base_mask(0.75) & (d["dir_margin"] >= m)],
            )
        )
    for pdir in (0.40, 0.50, 0.55, 0.60):
        techs.append(
            (
                f"p_dir_floor_{pdir:.2f}_th055",
                lambda d, pdir=pdir: d[(d["p"] >= 0.55) & (d["p_dir"] >= pdir)],
            )
        )

    # VIX regimes
    if "vix" in df.columns and df["vix"].notna().any():
        for vmax in (15, 18, 20, 22, 25):
            techs.append(
                (
                    f"vix_below_{vmax}_th055",
                    lambda d, vmax=vmax: d[(d["p"] >= 0.55) & (d["vix"].fillna(999) < vmax)],
                )
            )
        techs.append(
            (
                "vix_above_20_th055",
                lambda d: d[(d["p"] >= 0.55) & (d["vix"].fillna(0) >= 20)],
            )
        )

    # Training-joined premarket / vol gates on LIVE history
    if "premarket_volume_ratio" in df.columns:
        for r in (1.0, 1.5, 2.0, 2.5, 3.0):
            techs.append(
                (
                    f"hist_pm_vol_ge_{r}_th055",
                    lambda d, r=r: d[(d["p"] >= 0.55) & (d["premarket_volume_ratio"].fillna(0) >= r)],
                )
            )
            techs.append(
                (
                    f"hist_pm_vol_ge_{r}_th065",
                    lambda d, r=r: d[(d["p"] >= 0.65) & (d["premarket_volume_ratio"].fillna(0) >= r)],
                )
            )
    if "premarket_gap_pct" in df.columns:
        for g in (0.005, 0.01, 0.015, 0.02):
            techs.append(
                (
                    f"hist_pm_gap_align_g{g}_th055",
                    lambda d, g=g: d[
                        (d["p"] >= 0.55)
                        & (
                            ((d["direction"] == "LONG") & (d["premarket_gap_pct"].fillna(0) >= g))
                            | ((d["direction"] == "SHORT") & (d["premarket_gap_pct"].fillna(0) <= -g))
                        )
                    ],
                )
            )
            techs.append(
                (
                    f"hist_pm_gap_align_short_g{g}_th055",
                    lambda d, g=g: d[
                        (d["p"] >= 0.55)
                        & (d["direction"] == "SHORT")
                        & (d["premarket_gap_pct"].fillna(0) <= -g)
                    ],
                )
            )
    if "premarket_volume_ratio" in df.columns and "premarket_gap_pct" in df.columns:
        techs.append(
            (
                "hist_pm_vol2_gap_align_01_th055",
                lambda d: d[
                    (d["p"] >= 0.55)
                    & (d["premarket_volume_ratio"].fillna(0) >= 2.0)
                    & (
                        ((d["direction"] == "LONG") & (d["premarket_gap_pct"].fillna(0) >= 0.01))
                        | ((d["direction"] == "SHORT") & (d["premarket_gap_pct"].fillna(0) <= -0.01))
                    )
                ],
            )
        )
    if "vol_z_score" in df.columns:
        for z in (0.5, 1.0, 1.5, 2.0):
            techs.append(
                (
                    f"hist_volz_ge_{z}_th055",
                    lambda d, z=z: d[(d["p"] >= 0.55) & (d["vol_z_score"].fillna(-9) >= z)],
                )
            )
    if "overnight_sentiment_mean" in df.columns:
        techs.append(
            (
                "hist_sent_align_th055",
                lambda d: d[
                    (d["p"] >= 0.55)
                    & (
                        ((d["direction"] == "LONG") & (d["overnight_sentiment_mean"].fillna(0) > 0))
                        | ((d["direction"] == "SHORT") & (d["overnight_sentiment_mean"].fillna(0) < 0))
                    )
                ],
            )
        )
    if (
        "premarket_volume_ratio" in df.columns
        and "overnight_sentiment_mean" in df.columns
    ):
        techs.append(
            (
                "hist_pm_vol2_sent_align_th055",
                lambda d: d[
                    (d["p"] >= 0.55)
                    & (d["premarket_volume_ratio"].fillna(0) >= 2.0)
                    & (
                        ((d["direction"] == "LONG") & (d["overnight_sentiment_mean"].fillna(0) > 0))
                        | ((d["direction"] == "SHORT") & (d["overnight_sentiment_mean"].fillna(0) < 0))
                    )
                ],
            )
        )

    # Watchlist-rich gates
    if "coupling_alignment" in df.columns:
        techs.append(
            (
                "coupling_agree_th055",
                lambda d: d[
                    (d["p"] >= 0.55)
                    & (
                        ((d["direction"] == "LONG") & (d["coupling_alignment"].fillna(0) >= 0))
                        | ((d["direction"] == "SHORT") & (d["coupling_alignment"].fillna(0) <= 0))
                    )
                ],
            )
        )
        techs.append(
            (
                "coupling_strong_th055",
                lambda d: d[
                    (d["p"] >= 0.55)
                    & (
                        ((d["direction"] == "LONG") & (d["coupling_alignment"].fillna(0) > 0.1))
                        | ((d["direction"] == "SHORT") & (d["coupling_alignment"].fillna(0) < -0.1))
                    )
                ],
            )
        )

    if "gap_sentiment_agreement" in df.columns:
        techs.append(
            (
                "gap_sent_agree_th055",
                lambda d: d[(d["p"] >= 0.55) & (d["gap_sentiment_agreement"].fillna(0) >= 1)],
            )
        )
        techs.append(
            (
                "gap_sent_disagree_skip_th055",
                lambda d: d[(d["p"] >= 0.55) & (d["gap_sentiment_agreement"].fillna(1) >= 1)],
            )
        )

    if "expected_value" in df.columns:
        for ev in (0.0, 0.001, 0.0025, 0.004, 0.006, 0.01):
            techs.append(
                (
                    f"ev_floor_{ev}_th055",
                    lambda d, ev=ev: d[
                        (d["p"] >= 0.55)
                        & (d["expected_value"].notna())
                        & (d["expected_value"] >= ev)
                    ],
                )
            )
        # Rank top-K by EV within day among p>=0.55
        def topk_ev(d, k=3):
            sub = d[(d["p"] >= 0.55) & d["expected_value"].notna()].copy()
            if sub.empty:
                return sub
            return (
                sub.sort_values(["date", "expected_value"], ascending=[True, False])
                .groupby("date", group_keys=False)
                .head(k)
            )

        for k in (1, 2, 3, 5):
            techs.append((f"topk{k}_by_ev_th055", lambda d, k=k: topk_ev(d, k)))

    if "expected_signed_return" in df.columns:
        for floor in (0.005, 0.01, 0.015, 0.02):
            techs.append(
                (
                    f"abs_mag_floor_{floor}_th055",
                    lambda d, floor=floor: d[
                        (d["p"] >= 0.55)
                        & d["expected_signed_return"].notna()
                        & (d["expected_signed_return"].abs() >= floor)
                    ],
                )
            )
        techs.append(
            (
                "signed_mag_align_th055",
                lambda d: d[
                    (d["p"] >= 0.55)
                    & d["expected_signed_return"].notna()
                    & (
                        ((d["direction"] == "LONG") & (d["expected_signed_return"] > 0))
                        | ((d["direction"] == "SHORT") & (d["expected_signed_return"] < 0))
                    )
                ],
            )
        )

    if "top_signal" in df.columns:
        techs.append(
            (
                "top_signal_only",
                lambda d: d[d["top_signal"].fillna(False).astype(bool)],
            )
        )
        techs.append(
            (
                "top_signal_th055",
                lambda d: d[(d["p"] >= 0.55) & d["top_signal"].fillna(False).astype(bool)],
            )
        )

    if "is_earnings_day" in df.columns:
        techs.append(
            (
                "skip_earnings_day_th055",
                lambda d: d[(d["p"] >= 0.55) & (d["is_earnings_day"].fillna(0).astype(int) == 0)],
            )
        )
    if "days_to_earnings" in df.columns:
        techs.append(
            (
                "skip_near_earnings_2d_th055",
                lambda d: d[
                    (d["p"] >= 0.55)
                    & (d["days_to_earnings"].fillna(99).astype(float) > 2)
                ],
            )
        )

    if "calibrator_bypassed" in df.columns:
        techs.append(
            (
                "no_calibrator_bypass_th055",
                lambda d: d[
                    (d["p"] >= 0.55)
                    & (~d["calibrator_bypassed"].fillna(False).astype(bool))
                ],
            )
        )
        techs.append(
            (
                "only_calibrator_bypass_th055",
                lambda d: d[
                    (d["p"] >= 0.55)
                    & (d["calibrator_bypassed"].fillna(False).astype(bool))
                ],
            )
        )

    # Top-K by probability per day
    def topk_p(d, k=3, th=0.55):
        sub = d[d["p"] >= th].copy()
        if sub.empty:
            return sub
        return (
            sub.sort_values(["date", "p"], ascending=[True, False])
            .groupby("date", group_keys=False)
            .head(k)
        )

    for k in (1, 2, 3, 5):
        techs.append((f"topk{k}_by_p_th055", lambda d, k=k: topk_p(d, k, 0.55)))
        techs.append((f"topk{k}_by_p_th075", lambda d, k=k: topk_p(d, k, 0.75)))

    # Combos suggested by prior diagnostics
    techs.append(
        (
            "combo_short_bias_vix18_th065",
            lambda d: d[
                (d["p"] >= 0.65)
                & (d["direction"] == "SHORT")
                & (d["vix"].fillna(999) < 18 if "vix" in d.columns else True)
            ],
        )
    )
    if "expected_value" in df.columns:
        techs.append(
            (
                "combo_ev_pos_long_th055",
                lambda d: d[
                    (d["p"] >= 0.55)
                    & (d["direction"] == "LONG")
                    & (d["expected_value"].fillna(-1) >= 0.0025)
                ],
            )
        )

    return techs


def run_holdout_feature_gates(deadline: float, results: list) -> None:
    """Test training-frame feature gates on holdout using SAVED production model."""
    if _now() >= deadline or not TRAINING_DATA_PATH.exists():
        return
    try:
        from model import TwoStageModel
    except Exception as e:
        results.append({"name": "holdout_setup", "error": str(e)})
        return

    print("[sprint] loading production model for holdout gates (no retrain)…")
    try:
        model = TwoStageModel()
        model.load()
    except Exception as e:
        results.append({"name": "holdout_model_load", "error": str(e)})
        return

    sys.path.insert(0, str(ROOT / "backtest"))
    try:
        from walkforward_utils import load_training_df
    except Exception as e:
        results.append({"name": "holdout_data", "error": str(e)})
        return

    df = load_training_df()
    dates = sorted(pd.Index(df.index).unique())
    n = max(1, int(len(dates) * 0.05))
    holdout_dates = set(dates[-n:])
    mask = pd.Index(df.index).isin(holdout_dates)
    X_h = df.loc[mask, [c for c in FEATURE_COLUMNS if c in df.columns]]
    rets = df.loc[mask, "_intraday_return"].to_numpy(float)
    targets = df.loc[mask, "_target"].to_numpy() if "_target" in df.columns else None
    feats_full = df.loc[mask]
    print(f"[sprint] holdout rows={mask.sum()} days={n}; predicting…")
    probs = model.predict_for_trade(X_h)

    panel = probs.copy()
    panel["_ret"] = rets
    if targets is not None:
        panel["_target"] = targets
    for col in (
        "premarket_volume_ratio",
        "premarket_gap_pct",
        "overnight_gap",
        "vol_z_score",
        "vix",
        "vix_regime",
        "coupling_alignment",
        "gap_sentiment_agreement",
        "overnight_sentiment_mean",
        "realized_vol_20d",
    ):
        if col in feats_full.columns:
            panel[col] = feats_full[col].to_numpy()

    panel["p"] = panel.get("p_spike_trade", panel["p_spike"]).astype(float)
    panel["direction"] = np.where(panel["p_up"] >= panel["p_down"], "LONG", "SHORT")
    panel["signed"] = panel["_ret"] * np.where(panel["direction"] == "LONG", 1.0, -1.0)
    panel["actual_class"] = np.where(
        targets == 1 if targets is not None else False,
        "SPIKE",
        "FLAT",
    )
    # fix actual_class properly
    if targets is not None:
        panel["actual_class"] = np.where(targets == 1, "SPIKE", "FLAT")

    def hscore(sub: pd.DataFrame) -> dict:
        if len(sub) == 0:
            return {"signals": 0, "precision": None, "mean_signed": None, "mean_net_ev": None, "winrate": None, "sum_signed": None}
        signed = sub["signed"].to_numpy(float)
        prec = float((sub["actual_class"] == "SPIKE").mean())
        return {
            "signals": int(len(sub)),
            "precision": prec,
            "mean_signed": float(signed.mean()),
            "mean_net_ev": float((signed - EV_COST_BUFFER).mean()),
            "winrate": float((signed > 0).mean()),
            "sum_signed": float(signed.sum()),
            "source": "holdout",
        }

    gates = []
    # baseline
    gates.append(("holdout_th075", panel[panel["p"] >= 0.75]))
    gates.append(("holdout_th055", panel[panel["p"] >= 0.55]))
    if "premarket_volume_ratio" in panel.columns:
        for r in (1.0, 1.5, 2.0, 3.0):
            gates.append(
                (
                    f"holdout_pm_vol_ge_{r}_th055",
                    panel[(panel["p"] >= 0.55) & (panel["premarket_volume_ratio"].fillna(0) >= r)],
                )
            )
    if "premarket_gap_pct" in panel.columns:
        for g in (0.005, 0.01, 0.02):
            gates.append(
                (
                    f"holdout_pm_gap_abs_ge_{g}_th055",
                    panel[(panel["p"] >= 0.55) & (panel["premarket_gap_pct"].fillna(0).abs() >= g)],
                )
            )
            # gap direction align
            gates.append(
                (
                    f"holdout_pm_gap_align_th055_g{g}",
                    panel[
                        (panel["p"] >= 0.55)
                        & (
                            ((panel["direction"] == "LONG") & (panel["premarket_gap_pct"].fillna(0) >= g))
                            | ((panel["direction"] == "SHORT") & (panel["premarket_gap_pct"].fillna(0) <= -g))
                        )
                    ],
                )
            )
    if "vol_z_score" in panel.columns:
        for z in (0.5, 1.0, 1.5):
            gates.append(
                (
                    f"holdout_volz_ge_{z}_th055",
                    panel[(panel["p"] >= 0.55) & (panel["vol_z_score"].fillna(-9) >= z)],
                )
            )
    if "overnight_sentiment_mean" in panel.columns:
        gates.append(
            (
                "holdout_sent_align_th055",
                panel[
                    (panel["p"] >= 0.55)
                    & (
                        ((panel["direction"] == "LONG") & (panel["overnight_sentiment_mean"].fillna(0) > 0))
                        | ((panel["direction"] == "SHORT") & (panel["overnight_sentiment_mean"].fillna(0) < 0))
                    )
                ],
            )
        )
    # short vs long on holdout
    gates.append(("holdout_long_th075", panel[(panel["p"] >= 0.75) & (panel["direction"] == "LONG")]))
    gates.append(("holdout_short_th075", panel[(panel["p"] >= 0.75) & (panel["direction"] == "SHORT")]))
    gates.append(("holdout_long_th055", panel[(panel["p"] >= 0.55) & (panel["direction"] == "LONG")]))
    gates.append(("holdout_short_th055", panel[(panel["p"] >= 0.55) & (panel["direction"] == "SHORT")]))

    for name, sub in gates:
        if _now() >= deadline:
            break
        m = hscore(sub)
        m["name"] = name
        results.append(m)
        print(f"  [holdout] {name}: n={m['signals']} ev={m['mean_net_ev']}")


def ingest_papers() -> dict:
    skill = Path.home() / ".cursor" / "skills" / "research-papers-to-markdown"
    py = skill / ".venv" / "bin" / "python"
    ingest = skill / "scripts" / "ingest_research.py"
    if not ingest.exists():
        return {"ok": False, "error": "skill missing"}
    out = ROOT / "docs" / "research"
    out.mkdir(parents=True, exist_ok=True)
    queries = [
        "stock return prediction false positives long bias intraday",
        "premarket volume gap trading strategy machine learning",
        "asymmetric trading long short equity jump detection",
    ]
    ingested = []
    for q in queries:
        cmd = [
            str(py if py.exists() else sys.executable),
            str(ingest),
            "--query",
            q,
            "--max-search",
            "6",
            "--top",
            "2",
            "--output-dir",
            str(out),
        ]
        try:
            cp = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, timeout=180)
            ingested.append({"query": q, "ok": cp.returncode == 0, "tail": (cp.stdout or "")[-500:]})
        except Exception as e:
            ingested.append({"query": q, "ok": False, "error": str(e)})
    return {"ok": True, "ingested": ingested}


def rank_key(r: dict):
    ev = r.get("mean_net_ev")
    n = r.get("signals") or 0
    if ev is None or n < 5:
        return (-1e9, -1e9, -1e9, 0)
    # Prefer live history over holdout; then EV, precision, sample size
    src = r.get("source") or ""
    src_bonus = 2 if src.startswith("history") else (1 if src == "bootstrap" else 0)
    return (src_bonus, ev, r.get("precision") or 0, min(n, 40))


def _unique_best(results: list) -> list:
    """Keep best row per technique name."""
    best = {}
    for r in results:
        name = r.get("name")
        if not name or r.get("mean_net_ev") is None:
            continue
        prev = best.get(name)
        if prev is None or rank_key(r) > rank_key(prev):
            best[name] = r
    return sorted(best.values(), key=rank_key, reverse=True)


def write_outputs(results: list, papers: dict | None, elapsed: float) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ranked = sorted(
        [r for r in results if r.get("mean_net_ev") is not None],
        key=rank_key,
        reverse=True,
    )
    # Best on live history specifically
    hist_best = next(
        (
            r
            for r in ranked
            if str(r.get("source", "")).startswith("history") and (r.get("signals") or 0) >= 5
        ),
        None,
    )
    hold_best = next(
        (
            r
            for r in ranked
            if r.get("source") == "holdout" and (r.get("signals") or 0) >= 5
        ),
        None,
    )
    payload = {
        "elapsed_sec": elapsed,
        "n_techniques": len(results),
        "n_unique": len({r.get("name") for r in results if r.get("name")}),
        "top": ranked[:30],
        "best_history": hist_best,
        "best_holdout": hold_best,
        # Keep only top + uniques for disk/memory; full dump is too large for 30m loops
        "unique_best": _unique_best(results)[:80],
        "papers": papers,
        "recommendation": None,
    }
    best = hist_best or (ranked[0] if ranked else None)
    if best:
        payload["recommendation"] = {
            "technique": best.get("name"),
            "source": best.get("source"),
            "mean_net_ev": best.get("mean_net_ev"),
            "precision": best.get("precision"),
            "signals": best.get("signals"),
            "sum_signed": best.get("sum_signed"),
            "holdout_corroboration": hold_best,
            "rationale": (
                "Best mean net EV on live validation history (≥5 signals). "
                "Holdout is corroboration only."
            ),
        }
    STATE_PATH.write_text(json.dumps(payload, indent=2, default=str))

    lines = [
        "# Research sprint results",
        "",
        f"- Elapsed: **{elapsed/60:.1f} min**",
        f"- Techniques scored: **{len(results)}**",
        "",
    ]
    if payload["recommendation"]:
        rec = payload["recommendation"]
        lines += [
            "## Recommended next step",
            "",
            f"**`{rec['technique']}`** (source: {rec.get('source')})",
            "",
            f"- Mean net EV: **{(rec['mean_net_ev'] or 0)*100:+.2f}%**",
            f"- Precision: **{(rec['precision'] or 0):.1%}**",
            f"- Signals: **{rec['signals']}**",
            f"- Sum signed: **{(rec['sum_signed'] or 0)*100:+.1f}%**",
            "",
        ]
        if hold_best:
            lines += [
                "### Holdout corroboration (optimistic)",
                "",
                f"- `{hold_best.get('name')}`: net EV "
                f"**{(hold_best.get('mean_net_ev') or 0)*100:+.2f}%**, "
                f"n={hold_best.get('signals')}, prec={(hold_best.get('precision') or 0):.1%}",
                "",
            ]
    lines += [
        "## Top techniques (history preferred)",
        "",
        "| Technique | Source | N | Prec | Mean signed | Net EV | Winrate | Sum |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    shown = 0
    for r in ranked:
        if (r.get("signals") or 0) < 5:
            continue
        lines.append(
            f"| `{r.get('name')}` | {r.get('source')} | {r.get('signals')} | "
            f"{(r.get('precision') or 0):.1%} | "
            f"{(r.get('mean_signed') or 0)*100:+.2f}% | "
            f"{(r.get('mean_net_ev') or 0)*100:+.2f}% | "
            f"{(r.get('winrate') or 0):.1%} | "
            f"{(r.get('sum_signed') or 0)*100:+.1f}% |"
        )
        shown += 1
        if shown >= 30:
            break
    lines += [
        "",
        "## Notes",
        "",
        "- **History** = past validation predictions (closest to live).",
        "- **Holdout** = last 5% of training dates with production model (optimistic).",
        "- Prefer history-positive techniques before changing production.",
        "",
    ]
    MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    MD_PATH.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--hist-dir", type=Path, default=ROOT / "output" / "hist_eval")
    ap.add_argument("--skip-papers", action="store_true")
    ap.add_argument("--skip-holdout", action="store_true")
    args = ap.parse_args()

    start = _now()
    deadline = start + args.minutes * 60
    results: list[dict] = []
    papers = None

    print(f"[sprint] start; deadline in {args.minutes} min")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not args.skip_papers and _now() < deadline:
        print("[sprint] ingesting papers…")
        try:
            papers = ingest_papers()
        except Exception as e:
            papers = {"ok": False, "error": str(e)}
        write_outputs(results, papers, _now() - start)

    print("[sprint] loading history panel…")
    df = load_hist_panel(args.hist_dir)
    techs = technique_catalog(df)
    print(f"[sprint] {len(techs)} history techniques to score")

    for i, (name, fn) in enumerate(techs, 1):
        if _now() >= deadline:
            print("[sprint] time up mid history sweep")
            break
        try:
            sub = fn(df)
            m = score(sub)
            m["name"] = name
            m["source"] = "history"
            results.append(m)
            if i % 10 == 0 or (m["mean_net_ev"] is not None and m["mean_net_ev"] > 0 and m["signals"] >= 5):
                print(
                    f"  [{i}/{len(techs)}] {name}: n={m['signals']} "
                    f"ev={m['mean_net_ev']} prec={m['precision']}"
                )
        except Exception as e:
            results.append({"name": name, "error": str(e), "trace": traceback.format_exc()[-500:]})
        if i % 15 == 0:
            write_outputs(results, papers, _now() - start)

    if not args.skip_holdout and _now() < deadline:
        try:
            run_holdout_feature_gates(deadline, results)
        except Exception as e:
            results.append({"name": "holdout_block", "error": str(e), "trace": traceback.format_exc()[-800:]})

    # If time remains, grid-search best history combos around top picks
    if _now() < deadline:
        print("[sprint] refining around best history EV…")
        hist_ok = [
            r
            for r in results
            if r.get("source") == "history" and (r.get("signals") or 0) >= 5 and r.get("mean_net_ev") is not None
        ]
        hist_ok.sort(key=rank_key, reverse=True)
        # Exhaustive light grid: threshold x side x topk
        for th in (0.50, 0.55, 0.60, 0.65, 0.70):
            for side in ("BOTH", "LONG", "SHORT"):
                for k in (0, 1, 2, 3):  # 0 = no topk
                    if _now() >= deadline:
                        break
                    name = f"refine_{side}_th{th:.2f}_topk{k or 'all'}"
                    sub = df[df["p"] >= th]
                    if side != "BOTH":
                        sub = sub[sub["direction"] == side]
                    if k:
                        sub = (
                            sub.sort_values(["date", "p"], ascending=[True, False])
                            .groupby("date", group_keys=False)
                            .head(k)
                        )
                    m = score(sub)
                    m["name"] = name
                    m["source"] = "history_refine"
                    results.append(m)

    # Burn remaining wall-clock with CV / bootstrap / denser searches (memory-safe)
    print("[sprint] filling remaining time with CV + bootstrap + dense search…")
    name_to_fn = dict(technique_catalog(df))
    days = sorted(df["date"].dropna().unique())
    rng = np.random.default_rng(7)
    round_i = 0
    # Cap in-memory results size
    MAX_RESULTS = 4000

    def _trim():
        nonlocal results
        if len(results) > MAX_RESULTS:
            results = _unique_best(results) + [
                r for r in results if r.get("mean_net_ev") is None
            ][-50:]

    while _now() < deadline:
        round_i += 1
        try:
            hist_ok = [
                r
                for r in _unique_best(results)
                if str(r.get("source", "")).startswith("history")
                and (r.get("signals") or 0) >= 5
            ]
            candidates = [r["name"] for r in hist_ok[:12] if r["name"] in name_to_fn]
            if not candidates:
                candidates = [n for n, _ in list(name_to_fn.items())[:12]]

            day_ts = pd.to_datetime(days)
            weeks = sorted({d.strftime("%Y-%W") for d in day_ts})
            for name in candidates:
                if _now() >= deadline:
                    break
                fn = name_to_fn[name]
                fold_evs = []
                for w in weeks:
                    if _now() >= deadline:
                        break
                    hold_days = {d.strftime("%Y-%m-%d") for d in day_ts if d.strftime("%Y-%W") == w}
                    try:
                        sub = fn(df)
                        sub = sub[sub["date"].isin(hold_days)]
                        m = score(sub)
                        if m["mean_net_ev"] is not None and m["signals"] >= 1:
                            fold_evs.append(m["mean_net_ev"])
                    except Exception:
                        continue
                if fold_evs:
                    results.append(
                        {
                            "name": f"cvweek_{name}",
                            "source": "history_cv",
                            "signals": int(score(fn(df)).get("signals") or 0),
                            "precision": None,
                            "mean_signed": float(np.mean(fold_evs)),
                            "mean_net_ev": float(np.mean(fold_evs)),
                            "winrate": float(np.mean(np.asarray(fold_evs) > 0)),
                            "sum_signed": float(np.sum(fold_evs)),
                            "cv_folds": len(fold_evs),
                            "cv_p10": float(np.percentile(fold_evs, 10)),
                            "cv_p90": float(np.percentile(fold_evs, 90)),
                        }
                    )

            for name in candidates[:8]:
                if _now() >= deadline:
                    break
                fn = name_to_fn[name]
                boots = []
                for _ in range(40):
                    if _now() >= deadline:
                        break
                    sample_days = rng.choice(days, size=max(10, len(days) // 2), replace=True)
                    try:
                        sub = fn(df)
                        sub = sub[sub["date"].isin(sample_days)]
                        m = score(sub)
                        if m["mean_net_ev"] is not None:
                            boots.append(m["mean_net_ev"])
                    except Exception:
                        continue
                if boots:
                    results.append(
                        {
                            "name": f"bootstrap_{name}",
                            "source": "bootstrap",
                            "signals": int(score(fn(df)).get("signals") or 0),
                            "mean_net_ev": float(np.mean(boots)),
                            "precision": None,
                            "mean_signed": float(np.mean(boots)),
                            "winrate": float(np.mean(np.asarray(boots) > 0)),
                            "sum_signed": None,
                            "boot_p10": float(np.percentile(boots, 10)),
                            "boot_p90": float(np.percentile(boots, 90)),
                            "boot_n": len(boots),
                        }
                    )

            if "premarket_volume_ratio" in df.columns and _now() < deadline:
                for _ in range(30):
                    if _now() >= deadline:
                        break
                    th = float(rng.uniform(0.50, 0.80))
                    r = float(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0]))
                    side = str(rng.choice(["BOTH", "LONG", "SHORT"]))
                    use_gap = bool(rng.integers(0, 2)) and "premarket_gap_pct" in df.columns
                    use_sent = bool(rng.integers(0, 2)) and "overnight_sentiment_mean" in df.columns
                    use_volz = bool(rng.integers(0, 2)) and "vol_z_score" in df.columns
                    g = float(rng.choice([0.005, 0.01, 0.015, 0.02]))
                    z = float(rng.choice([0.5, 1.0, 1.5]))
                    sub = df[(df["p"] >= th) & (df["premarket_volume_ratio"].fillna(0) >= r)]
                    if side != "BOTH":
                        sub = sub[sub["direction"] == side]
                    if use_gap and len(sub):
                        sub = sub[
                            ((sub["direction"] == "LONG") & (sub["premarket_gap_pct"].fillna(0) >= g))
                            | ((sub["direction"] == "SHORT") & (sub["premarket_gap_pct"].fillna(0) <= -g))
                        ]
                    if use_sent and len(sub):
                        sub = sub[
                            ((sub["direction"] == "LONG") & (sub["overnight_sentiment_mean"].fillna(0) > 0))
                            | ((sub["direction"] == "SHORT") & (sub["overnight_sentiment_mean"].fillna(0) < 0))
                        ]
                    if use_volz and len(sub):
                        sub = sub[sub["vol_z_score"].fillna(-9) >= z]
                    m = score(sub)
                    m["name"] = (
                        f"rand_pm{r}_{side}_th{th:.3f}"
                        f"{'_gap' if use_gap else ''}"
                        f"{'_sent' if use_sent else ''}"
                        f"{'_volz' if use_volz else ''}"
                    )
                    m["source"] = "history_dense"
                    results.append(m)

            _trim()
            write_outputs(results, papers, _now() - start)
            print(f"[sprint] round {round_i}; {deadline - _now():.0f}s left; n={len(results)}")
        except Exception as e:
            print(f"[sprint] round {round_i} error (continuing): {e}")
            traceback.print_exc()
            write_outputs(results, papers, _now() - start)
        time.sleep(5)

    elapsed = _now() - start
    write_outputs(results, papers, elapsed)
    print(f"[sprint] done in {elapsed:.0f}s; wrote {STATE_PATH} and {MD_PATH}")
    rec = json.loads(STATE_PATH.read_text()).get("recommendation")
    if rec:
        print("[sprint] RECOMMENDATION:", json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()

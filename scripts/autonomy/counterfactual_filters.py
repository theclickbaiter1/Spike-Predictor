#!/usr/bin/env python3
"""
counterfactual_filters.py — A/B test autonomy proposals AS IF implemented.

Replays gates on hist_eval history (+ watchlists when available) and optional
walk-forward holdout. Does not mutate production config.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from config import EV_COST_BUFFER, TRAINING_DATA_PATH


def _load_history(hist_dir: Path) -> pd.DataFrame:
    frames = []
    merged = hist_dir / "merged_history.csv"
    if merged.exists():
        frames.append(pd.read_csv(merged))
    for p in sorted(hist_dir.glob("v_*/**/history.csv")):
        try:
            frames.append(pd.read_csv(p))
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates(subset=["date", "ticker"]).sort_values(["date", "ticker"])


def _load_watchlists(hist_dir: Path) -> pd.DataFrame:
    frames = []
    for p in sorted(hist_dir.rglob("watchlist_*.csv")):
        try:
            w = pd.read_csv(p)
            if "date" not in w.columns:
                # parse from filename …watchlist_YYYY-MM-DD.csv
                stem = p.stem
                if "_" in stem:
                    w["date"] = stem.split("_", 1)[1]
            frames.append(w)
        except Exception:
            continue
    for p in sorted(hist_dir.rglob("spike_history.csv")):
        try:
            frames.append(pd.read_csv(p))
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    keep = [
        c
        for c in (
            "date",
            "ticker",
            "expected_signed_return",
            "expected_value",
            "expected_abs_return",
            "coupling_alignment",
            "gap_sentiment_agreement",
        )
        if c in df.columns
    ]
    if "date" not in keep or "ticker" not in keep:
        return pd.DataFrame()
    df = df[keep].drop_duplicates(subset=["date", "ticker"])
    return df


def _score_rows(sel: pd.DataFrame, cost: float) -> dict:
    if sel.empty:
        return {
            "signals": 0,
            "days": 0,
            "precision": None,
            "direction_accuracy_on_spikes": None,
            "mean_signed_return": None,
            "mean_net_ev_proxy": None,
            "winrate": None,
            "sum_signed_return": None,
            "long_share": None,
        }
    actual_spike = sel["actual_class"].astype(str) != "FLAT"
    signed = sel["signed_return"].to_numpy(dtype=float)
    net = signed - cost
    dir_rows = sel[actual_spike]
    dir_acc = (
        float((dir_rows["pred_dir"] == dir_rows["actual_dir"]).mean())
        if len(dir_rows)
        else None
    )
    return {
        "signals": int(len(sel)),
        "days": int(sel["date"].nunique()),
        "precision": float(actual_spike.mean()),
        "direction_accuracy_on_spikes": dir_acc,
        "mean_signed_return": float(signed.mean()),
        "mean_net_ev_proxy": float(net.mean()),
        "winrate": float((signed > 0).mean()),
        "sum_signed_return": float(signed.sum()),
        "long_share": float((sel["direction"] == "LONG").mean()),
    }


def prepare_panel(hist_dir: Path) -> pd.DataFrame:
    hist = _load_history(hist_dir)
    if hist.empty:
        raise SystemExit(f"No history under {hist_dir}")
    wl = _load_watchlists(hist_dir)
    if not wl.empty:
        hist = hist.merge(wl, on=["date", "ticker"], how="left")
    else:
        hist["expected_signed_return"] = np.nan

    p_trade = hist["p_spike_trade"] if "p_spike_trade" in hist.columns else pd.Series(np.nan, index=hist.index)
    p_spike = hist["p_spike"]
    hist["p"] = p_trade.where(p_trade.notna() & (p_trade > 0), p_spike)
    hist["direction"] = np.where(hist["p_up"] >= hist["p_down"], "LONG", "SHORT")
    hist["pred_dir"] = hist["direction"].map({"LONG": "SPIKE UP", "SHORT": "SPIKE DOWN"})
    hist["actual_dir"] = hist["actual_class"].astype(str)
    hist["signed_return"] = hist["actual_return"].astype(float) * np.where(
        hist["direction"] == "LONG", 1.0, -1.0
    )
    hist["dir_margin"] = np.where(
        hist["p"] > 0,
        np.maximum(hist["p_up"], hist["p_down"]) / hist["p"],
        0.0,
    )
    # Model EV when magnitude available; else None for gate
    esr = hist.get("expected_signed_return")
    hist["model_edge"] = hist["p"] * esr.astype(float) - EV_COST_BUFFER
    hist["has_model_edge"] = esr.notna()
    return hist


def apply_filters(
    df: pd.DataFrame,
    *,
    min_trade_threshold: float,
    direction_margin_min: float,
    ev_min_edge: float | None,
    skip_shorts: bool,
    require_model_ev: bool,
) -> pd.DataFrame:
    m = df["p"] >= min_trade_threshold
    m &= df["dir_margin"] >= direction_margin_min
    if skip_shorts:
        m &= df["direction"] == "LONG"
    if require_model_ev and ev_min_edge is not None:
        # Only enforce EV where we have watchlist magnitude; else drop those rows
        # when requiring EV, or score subset separately.
        m &= df["has_model_edge"] & (df["model_edge"] >= ev_min_edge)
    elif ev_min_edge is not None:
        # Soft: if edge present, require it; if missing, keep (history-only days)
        m &= (~df["has_model_edge"]) | (df["model_edge"] >= ev_min_edge)
    return df.loc[m].copy()


def run_hist_sweep(df: pd.DataFrame) -> list[dict]:
    scenarios = [
        {
            "id": "baseline",
            "label": "Current production-like (0.75 / margin 0.18 / no long-only / soft EV 0.0025)",
            "min_trade_threshold": 0.75,
            "direction_margin_min": 0.18,
            "ev_min_edge": 0.0025,
            "skip_shorts": False,
            "require_model_ev": False,
        },
        {
            "id": "long_only",
            "label": "Proposal: SKIP_SHORTS only",
            "min_trade_threshold": 0.75,
            "direction_margin_min": 0.18,
            "ev_min_edge": 0.0025,
            "skip_shorts": True,
            "require_model_ev": False,
        },
        {
            "id": "thresh_080",
            "label": "Proposal: MIN_TRADE_THRESHOLD=0.80",
            "min_trade_threshold": 0.80,
            "direction_margin_min": 0.18,
            "ev_min_edge": 0.0025,
            "skip_shorts": False,
            "require_model_ev": False,
        },
        {
            "id": "ev_edge_004",
            "label": "Proposal: EV_MIN_EDGE=0.004 (soft where no magnitude)",
            "min_trade_threshold": 0.75,
            "direction_margin_min": 0.18,
            "ev_min_edge": 0.004,
            "skip_shorts": False,
            "require_model_ev": False,
        },
        {
            "id": "dir_margin_025",
            "label": "Proposal: DIRECTION_MARGIN_MIN=0.25",
            "min_trade_threshold": 0.75,
            "direction_margin_min": 0.25,
            "ev_min_edge": 0.0025,
            "skip_shorts": False,
            "require_model_ev": False,
        },
        {
            "id": "dir_margin_030",
            "label": "Proposal: DIRECTION_MARGIN_MIN=0.30",
            "min_trade_threshold": 0.75,
            "direction_margin_min": 0.30,
            "ev_min_edge": 0.0025,
            "skip_shorts": False,
            "require_model_ev": False,
        },
        {
            "id": "combo_long_080",
            "label": "Combo: long-only + threshold 0.80",
            "min_trade_threshold": 0.80,
            "direction_margin_min": 0.18,
            "ev_min_edge": 0.0025,
            "skip_shorts": True,
            "require_model_ev": False,
        },
        {
            "id": "combo_strict",
            "label": "Combo: long-only + 0.80 + margin 0.25 + EV 0.004",
            "min_trade_threshold": 0.80,
            "direction_margin_min": 0.25,
            "ev_min_edge": 0.004,
            "skip_shorts": True,
            "require_model_ev": False,
        },
        {
            "id": "ev_hard_subset",
            "label": "EV gate HARD (watchlist days only) edge≥0.004 + long-only + 0.75",
            "min_trade_threshold": 0.75,
            "direction_margin_min": 0.18,
            "ev_min_edge": 0.004,
            "skip_shorts": True,
            "require_model_ev": True,
        },
    ]

    results = []
    for s in scenarios:
        sel = apply_filters(
            df,
            min_trade_threshold=s["min_trade_threshold"],
            direction_margin_min=s["direction_margin_min"],
            ev_min_edge=s["ev_min_edge"],
            skip_shorts=s["skip_shorts"],
            require_model_ev=s["require_model_ev"],
        )
        metrics = _score_rows(sel, EV_COST_BUFFER)
        baseline_sum = None
        results.append({**s, **metrics})
    return results


def run_grid(df: pd.DataFrame) -> list[dict]:
    """Full factorial on proposed knobs (history replay)."""
    grid = {
        "min_trade_threshold": [0.75, 0.80],
        "direction_margin_min": [0.18, 0.25, 0.30],
        "ev_min_edge": [0.0025, 0.004],
        "skip_shorts": [False, True],
    }
    rows = []
    keys = list(grid.keys())
    for vals in product(*[grid[k] for k in keys]):
        params = dict(zip(keys, vals))
        sel = apply_filters(df, require_model_ev=False, **params)
        m = _score_rows(sel, EV_COST_BUFFER)
        rows.append({"id": "grid", **params, **m})
    # rank by mean_net_ev_proxy then precision (None last)
    def key(r):
        ev = r["mean_net_ev_proxy"]
        pr = r["precision"]
        n = r["signals"]
        if ev is None or n < 3:
            return (-1e9, -1e9, 0)
        return (ev, pr or 0, n)

    rows.sort(key=key, reverse=True)
    return rows


def run_holdout_diagnostics() -> dict:
    """Walk-forward holdout with custom threshold + long-only fork."""
    if not TRAINING_DATA_PATH.exists():
        return {"ok": False, "error": f"missing {TRAINING_DATA_PATH}"}

    sys.path.insert(0, str(ROOT / "backtest"))
    try:
        from walkforward_utils import (  # type: ignore
            load_training_df,
            quick_holdout_oos_precision,
            train_model_fast,
        )
    except Exception as e:
        return {"ok": False, "error": str(e)}

    import pandas as pd

    df = load_training_df()
    dates = sorted(pd.Index(df.index).unique())
    train_until = str(pd.Timestamp(dates[-1]).date())
    model = train_model_fast(train_until, df)

    # replicate holdout slice logic
    n = max(1, int(len(dates) * 0.05))
    holdout_dates = set(dates[-n:])
    mask = pd.Index(df.index).isin(holdout_dates)
    from config import FEATURE_COLUMNS

    X_h = df.loc[mask, FEATURE_COLUMNS]
    if "_intraday_return" not in df.columns:
        return {"ok": False, "error": "no _intraday_return on training frame"}
    rets = df.loc[mask, "_intraday_return"]
    targets = df.loc[mask, "_target"] if "_target" in df.columns else None
    probs = model.predict_for_trade(X_h)

    def holdout_metrics(threshold: float, skip_shorts: bool, margin: float) -> dict:
        signed = []
        correct_spike = []
        # Use positional alignment — DatetimeIndex is duplicated across tickers.
        ret_arr = rets.to_numpy(dtype=float)
        tgt_arr = targets.to_numpy() if targets is not None else None
        for i in range(len(probs)):
            row = probs.iloc[i]
            p_trade = float(row.get("p_spike_trade", row.get("p_spike", 0)))
            if p_trade < threshold:
                continue
            p_up = float(row["p_up"])
            p_down = float(row["p_down"])
            if p_trade > 0 and max(p_up, p_down) / p_trade < margin:
                continue
            direction = 1 if p_up > p_down else -1
            if skip_shorts and direction < 0:
                continue
            signed.append(float(ret_arr[i]) * direction)
            if tgt_arr is not None:
                correct_spike.append(int(tgt_arr[i]) == 1)
        if not signed:
            return {
                "signals": 0,
                "precision": None,
                "mean_signed_return": None,
                "mean_net_ev_proxy": None,
                "winrate": None,
            }
        signed_a = np.asarray(signed, float)
        return {
            "signals": int(len(signed_a)),
            "precision": float(np.mean(correct_spike)) if correct_spike else None,
            "mean_signed_return": float(signed_a.mean()),
            "mean_net_ev_proxy": float((signed_a - EV_COST_BUFFER).mean()),
            "winrate": float((signed_a > 0).mean()),
            "sum_signed_return": float(signed_a.sum()),
        }

    out = {
        "ok": True,
        "holdout_days": n,
        "baseline_oos_precision_fn": float(
            quick_holdout_oos_precision(model, df, holdout_frac=0.05, threshold=0.75)
        ),
        "scenarios": {},
    }
    for name, kwargs in [
        ("holdout_baseline_075", dict(threshold=0.75, skip_shorts=False, margin=0.18)),
        ("holdout_long_only_075", dict(threshold=0.75, skip_shorts=True, margin=0.18)),
        ("holdout_thresh_080", dict(threshold=0.80, skip_shorts=False, margin=0.18)),
        ("holdout_margin_025", dict(threshold=0.75, skip_shorts=False, margin=0.25)),
        ("holdout_combo_long_080", dict(threshold=0.80, skip_shorts=True, margin=0.18)),
        ("holdout_combo_strict", dict(threshold=0.80, skip_shorts=True, margin=0.25)),
        ("holdout_baseline_055", dict(threshold=0.55, skip_shorts=False, margin=0.18)),
        ("holdout_long_only_055", dict(threshold=0.55, skip_shorts=True, margin=0.18)),
    ]:
        out["scenarios"][name] = holdout_metrics(**kwargs)
    return out


def write_report(hist_results: list[dict], grid_top: list[dict], holdout: dict, path: Path) -> None:
    lines = [
        "# Counterfactual filter diagnostics",
        "",
        "Simulates autonomy proposals **as if implemented** on historical validation "
        "predictions (and walk-forward holdout). Production config was not changed.",
        "",
        "## Headline (history replay)",
        "",
        "| Scenario | Signals | Precision | Mean signed | Net EV proxy | Winrate | Sum signed |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def pct(x, digits=2):
        if x is None:
            return "—"
        return f"{x * 100:+.{digits}f}%"

    def pp(x):
        if x is None:
            return "—"
        return f"{x:.1%}"

    baseline = next((r for r in hist_results if r["id"] == "baseline"), None)
    for r in hist_results:
        delta = ""
        if baseline and r["id"] != "baseline" and r["mean_net_ev_proxy"] is not None and baseline["mean_net_ev_proxy"] is not None:
            d = r["mean_net_ev_proxy"] - baseline["mean_net_ev_proxy"]
            delta = f" (ΔEV {d*100:+.2f}pp)"
        lines.append(
            f"| {r['label']}{delta} | {r['signals']} | {pp(r['precision'])} | "
            f"{pct(r['mean_signed_return'])} | {pct(r['mean_net_ev_proxy'])} | "
            f"{pp(r['winrate'])} | {pct(r['sum_signed_return'])} |"
        )

    lines += [
        "",
        "## Top grid cells (by net EV proxy, min 3 signals)",
        "",
        "| thresh | margin | EV floor | long-only | N | prec | net EV | sum |",
        "|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for r in grid_top[:12]:
        if r["signals"] < 3:
            continue
        lines.append(
            f"| {r['min_trade_threshold']} | {r['direction_margin_min']} | {r['ev_min_edge']} | "
            f"{r['skip_shorts']} | {r['signals']} | {pp(r['precision'])} | "
            f"{pct(r['mean_net_ev_proxy'])} | {pct(r['sum_signed_return'])} |"
        )

    lines += ["", "## Walk-forward holdout (last 5% of dates)", ""]
    if not holdout.get("ok"):
        lines.append(f"_Holdout failed: {holdout.get('error')}_")
    else:
        lines.append(f"- Holdout days: **{holdout.get('holdout_days')}**")
        lines.append(
            f"- Library OOS precision @0.75: **{holdout.get('baseline_oos_precision_fn')}**"
        )
        lines += [
            "",
            "| Scenario | Signals | Precision | Mean signed | Net EV | Winrate |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, m in (holdout.get("scenarios") or {}).items():
            lines.append(
                f"| {name} | {m.get('signals', 0)} | {pp(m.get('precision'))} | "
                f"{pct(m.get('mean_signed_return'))} | {pct(m.get('mean_net_ev_proxy'))} | "
                f"{pp(m.get('winrate'))} |"
            )

    lines += [
        "",
        "## Notes",
        "",
        "- Direction sign is recomputed from `p_up` vs `p_down` (not production `pred_class`).",
        "- EV edge uses watchlist `expected_signed_return` when present; older history days lack it "
        "so soft EV gates barely change the full sample.",
        "- Sample sizes at ≥0.75 are small — treat deltas as directional, not definitive.",
        "- Liquidity-feature proposal was **not** simulated (needs new features + retrain).",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hist-dir", type=Path, default=ROOT / "output" / "hist_eval")
    ap.add_argument("--out-json", type=Path, default=ROOT / "output" / "autonomy" / "counterfactual_results.json")
    ap.add_argument("--out-md", type=Path, default=ROOT / "docs" / "autonomy" / "COUNTERFACTUAL_DIAGNOSTICS.md")
    ap.add_argument("--skip-holdout", action="store_true")
    args = ap.parse_args()

    df = prepare_panel(args.hist_dir)
    hist_results = run_hist_sweep(df)
    grid = run_grid(df)
    holdout = {"ok": False, "error": "skipped"} if args.skip_holdout else run_holdout_diagnostics()

    # Extra diagnostics: long vs short at key thresholds
    side_split = {}
    for th in (0.55, 0.65, 0.75):
        base = apply_filters(
            df,
            min_trade_threshold=th,
            direction_margin_min=0.18,
            ev_min_edge=None,
            skip_shorts=False,
            require_model_ev=False,
        )
        side_split[str(th)] = {
            "both": _score_rows(base, EV_COST_BUFFER),
            "long": _score_rows(base[base["direction"] == "LONG"], EV_COST_BUFFER),
            "short": _score_rows(base[base["direction"] == "SHORT"], EV_COST_BUFFER),
        }

    payload = {
        "n_history_rows": int(len(df)),
        "n_history_days": int(df["date"].nunique()),
        "n_with_model_edge": int(df["has_model_edge"].sum()),
        "scenarios": hist_results,
        "side_split": side_split,
        "grid_top": grid[:25],
        "holdout": holdout,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, default=str))
    write_report(hist_results, grid, holdout, args.out_md)
    # append side split to markdown
    md = args.out_md.read_text()
    extra = ["", "## Long vs short split (history)", ""]
    for th, sides in side_split.items():
        extra.append(f"### Threshold ≥ {th}")
        extra.append("")
        extra.append("| Side | N | Prec | Mean signed | Net EV | Winrate | Sum |")
        extra.append("|---|---:|---:|---:|---:|---:|---:|")
        for side, m in sides.items():
            extra.append(
                f"| {side} | {m['signals']} | "
                f"{'—' if m['precision'] is None else f'{m['precision']:.1%}'} | "
                f"{'—' if m['mean_signed_return'] is None else f'{m['mean_signed_return']*100:+.2f}%'} | "
                f"{'—' if m['mean_net_ev_proxy'] is None else f'{m['mean_net_ev_proxy']*100:+.2f}%'} | "
                f"{'—' if m['winrate'] is None else f'{m['winrate']:.1%}'} | "
                f"{'—' if m['sum_signed_return'] is None else f'{m['sum_signed_return']*100:+.2f}%'} |"
            )
        extra.append("")
    args.out_md.write_text(md + "\n".join(extra))
    print(json.dumps(payload, indent=2, default=str))
    print(f"\nWrote {args.out_json}")
    print(f"Wrote {args.out_md}")


if __name__ == "__main__":
    main()

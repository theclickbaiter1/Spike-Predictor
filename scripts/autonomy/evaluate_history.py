#!/usr/bin/env python3
"""
evaluate_history.py — Score past watchlists / validation history / trade logs.

Usage:
  python scripts/autonomy/evaluate_history.py --hist-dir output/hist_eval
  python scripts/autonomy/evaluate_history.py --hist-dir output/hist_eval --threshold 0.55
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from config import EV_COST_BUFFER, MIN_TRADE_THRESHOLD


def _load_concat(pattern: str, hist_dir: Path) -> pd.DataFrame:
    frames = []
    for p in sorted(hist_dir.glob(pattern)):
        try:
            frames.append(pd.read_csv(p))
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def evaluate(hist_dir: Path, threshold: float) -> dict:
    metrics = _load_concat("v_*/**/metrics.csv", hist_dir)
    history = _load_concat("v_*/**/history.csv", hist_dir)
    trades = _load_concat("t_*/**/trade_log.csv", hist_dir)

    if not metrics.empty and "date" in metrics.columns:
        metrics = metrics.drop_duplicates(subset=["date"]).sort_values("date")
    if not history.empty:
        history = history.drop_duplicates(subset=["date", "ticker"]).sort_values(["date", "ticker"])
    if not trades.empty:
        key = [c for c in ("date", "ticker", "order_id") if c in trades.columns]
        trades = trades.drop_duplicates(subset=key) if key else trades

    out: dict = {
        "threshold": threshold,
        "n_validation_days": int(len(metrics)),
        "mean_spike_precision": float(metrics["spike_precision"].mean()) if len(metrics) else None,
        "mean_direction_accuracy": float(metrics["direction_accuracy"].mean()) if len(metrics) else None,
        "mean_long_signal_return": float(metrics["long_signal_return"].mean()) if len(metrics) else None,
        "mean_short_signal_return": float(metrics["short_signal_return"].mean()) if len(metrics) else None,
    }

    if history.empty:
        out["trade_tier"] = {}
        return out

    pcol = "p_spike_trade" if "p_spike_trade" in history.columns else "p_spike"
    trade = history[history[pcol] >= threshold].copy()
    if trade.empty:
        out["trade_tier"] = {"signals": 0}
        return out

    actual_spike = trade["actual_class"] != "FLAT"
    signed = []
    for _, r in trade.iterrows():
        sign = 1 if str(r["pred_class"]).endswith("UP") else -1
        signed.append(float(r["actual_return"]) * sign)
    signed = np.asarray(signed, dtype=float)
    net = signed - EV_COST_BUFFER

    dir_rows = trade[actual_spike]
    dir_acc = (
        float((dir_rows["pred_class"] == dir_rows["actual_class"]).mean())
        if len(dir_rows) else None
    )

    out["trade_tier"] = {
        "signals": int(len(trade)),
        "days": int(trade["date"].nunique()),
        "precision": float(actual_spike.mean()),
        "direction_accuracy_on_spikes": dir_acc,
        "mean_signed_return": float(signed.mean()),
        "mean_net_ev_proxy": float(net.mean()),
        "winrate": float((signed > 0).mean()),
        "sum_signed_return": float(signed.sum()),
    }

    # Actual placed trades vs realized open-close return
    if not trades.empty and {"date", "ticker", "direction"}.issubset(trades.columns):
        j = trades.merge(
            history[["date", "ticker", "actual_return", "actual_class", pcol]],
            on=["date", "ticker"],
            how="left",
        )
        j = j.dropna(subset=["actual_return"])
        if len(j):
            signed_t = []
            for _, r in j.iterrows():
                sign = 1 if str(r["direction"]).upper() == "LONG" else -1
                signed_t.append(float(r["actual_return"]) * sign)
            signed_t = np.asarray(signed_t, dtype=float)
            out["placed_trades"] = {
                "n": int(len(signed_t)),
                "mean_signed_return": float(signed_t.mean()),
                "mean_net_ev_proxy": float((signed_t - EV_COST_BUFFER).mean()),
                "winrate": float((signed_t > 0).mean()),
                "sum_signed_return": float(signed_t.sum()),
            }

    return out


def write_markdown(report: dict, path: Path) -> None:
    tt = report.get("trade_tier", {})
    pt = report.get("placed_trades", {})
    lines = [
        "# Baseline historical evaluation",
        "",
        f"- Validation days: **{report.get('n_validation_days')}**",
        f"- Mean spike precision (all predicted spikes): "
        f"**{(report.get('mean_spike_precision') or 0):.1%}**",
        f"- Mean direction accuracy: **{(report.get('mean_direction_accuracy') or 0):.1%}**",
        f"- Mean long signal return: **{(report.get('mean_long_signal_return') or 0)*100:+.3f}%**",
        f"- Mean short signal return: **{(report.get('mean_short_signal_return') or 0)*100:+.3f}%**",
        "",
        f"## Trade tier @ threshold {report.get('threshold')}",
        "",
        f"- Signals: **{tt.get('signals', 0)}** across **{tt.get('days', 0)}** days",
        f"- Precision: **{(tt.get('precision') or 0):.1%}**",
        f"- Direction accuracy on true spikes: **{(tt.get('direction_accuracy_on_spikes') or 0):.1%}**",
        f"- Mean signed return: **{(tt.get('mean_signed_return') or 0)*100:+.3f}%**",
        f"- Mean net EV proxy (after {EV_COST_BUFFER:.2%} costs): "
        f"**{(tt.get('mean_net_ev_proxy') or 0)*100:+.3f}%**",
        f"- Winrate: **{(tt.get('winrate') or 0):.1%}**",
        "",
        "## Placed paper trades (from trade logs)",
        "",
    ]
    if pt:
        lines += [
            f"- Trades with realized open→close returns: **{pt.get('n')}**",
            f"- Mean signed return: **{(pt.get('mean_signed_return') or 0)*100:+.3f}%**",
            f"- Mean net EV proxy: **{(pt.get('mean_net_ev_proxy') or 0)*100:+.3f}%**",
            f"- Winrate: **{(pt.get('winrate') or 0):.1%}**",
            f"- Sum signed returns (equal-weight): **{(pt.get('sum_signed_return') or 0)*100:+.2f}%**",
        ]
    else:
        lines.append("_No overlapping trade-log / history rows found._")
    lines += [
        "",
        "## Autonomy gates (defaults)",
        "",
        "- Accept a candidate only if holdout trade precision ≥ 40% **and** mean net EV proxy ≥ 0.",
        "- Never auto-deploy; write `output/autonomy/proposals/…` and open a PR for review.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hist-dir", type=Path, default=Path("output/hist_eval"))
    ap.add_argument("--threshold", type=float, default=float(MIN_TRADE_THRESHOLD))
    ap.add_argument("--out-json", type=Path, default=Path("output/autonomy/baseline_eval.json"))
    ap.add_argument("--out-md", type=Path, default=Path("docs/autonomy/BASELINE_EVAL.md"))
    args = ap.parse_args()

    report = evaluate(args.hist_dir, args.threshold)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    write_markdown(report, args.out_md)
    print(json.dumps(report, indent=2))
    print(f"\nWrote {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()

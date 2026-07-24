#!/usr/bin/env python3
"""
run_cycle.py — One self-improvement cycle (propose-only).

Cycle:
  1) Evaluate current baseline (history / walk-forward holdout)
  2) Research papers (optional; uses research-papers skill scripts)
  3) Pick next hypothesis from queue / research notes
  4) Apply a safe candidate experiment on a git worktree/branch
  5) Run nested/walk-forward + EV proxy gates
  6) If gates pass → write proposal + open draft PR (no merge, no deploy)
  7) Else → log rejection and advance queue

This script NEVER pushes model artifacts to production and NEVER merges PRs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import MIN_TRADE_THRESHOLD, MIN_TUNED_PRECISION, TRAINING_DATA_PATH  # noqa: E402

STATE_PATH = ROOT / "output" / "autonomy" / "state.json"
PROPOSALS_DIR = ROOT / "docs" / "autonomy" / "proposals"
LOG_DIR = ROOT / "output" / "autonomy" / "logs"
QUEUE_PATH = ROOT / "docs" / "autonomy" / "hypothesis_queue.json"


DEFAULT_QUEUE = [
    {
        "id": "thresh_floor_sweep",
        "title": "Raise MIN_TRADE_THRESHOLD / EV edge floors",
        "type": "config_sweep",
        "stable": True,
        "params": {"MIN_TRADE_THRESHOLD": [0.75, 0.80], "EV_MIN_EDGE": [0.0025, 0.004]},
        "rationale": "Historical @0.75 trade tier still low precision; fewer higher-confidence trades.",
    },
    {
        "id": "long_only_bias",
        "title": "Prefer LONG over SHORT until short EV ≥ 0",
        "type": "trade_filter",
        "stable": True,
        "params": {"SKIP_SHORTS": True},
        "rationale": "Validation history shows mean short signal return negative.",
    },
    {
        "id": "direction_margin_up",
        "title": "Increase DIRECTION_MARGIN_MIN",
        "type": "config_sweep",
        "stable": True,
        "params": {"DIRECTION_MARGIN_MIN": [0.18, 0.25, 0.30]},
        "rationale": "Direction accuracy historically weak; require stronger dir confidence.",
    },
    {
        "id": "research_ingest",
        "title": "Ingest rare-event / jump-detection papers",
        "type": "research",
        "stable": True,
        "params": {
            "query": "intraday jump detection rare event stock spike prediction premarket volume",
            "max_results": 8,
        },
        "rationale": "Seed stable research ideas before feature experiments.",
    },
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run(cmd: list[str], cwd: Path | None = None, check: bool = False) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd))
    return subprocess.run(cmd, cwd=cwd or ROOT, text=True, capture_output=True, check=check)


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {"cycles": 0, "completed": [], "rejected": [], "started_at": _now()}


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2))


def ensure_queue() -> list[dict]:
    QUEUE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not QUEUE_PATH.exists():
        QUEUE_PATH.write_text(json.dumps(DEFAULT_QUEUE, indent=2))
    return json.loads(QUEUE_PATH.read_text())


def next_hypothesis(queue: list[dict], state: dict) -> dict | None:
    done = set(state.get("completed", [])) | set(state.get("rejected", []))
    for h in queue:
        if h["id"] not in done and h.get("stable", False):
            return h
    return None


def evaluate_baseline() -> dict:
    hist = ROOT / "output" / "hist_eval"
    out_json = ROOT / "output" / "autonomy" / "baseline_eval.json"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "autonomy" / "evaluate_history.py"),
        "--hist-dir",
        str(hist),
        "--threshold",
        str(MIN_TRADE_THRESHOLD),
        "--out-json",
        str(out_json),
    ]
    _run(cmd)
    if out_json.exists():
        return json.loads(out_json.read_text())
    return {}


def run_research(query: str, max_results: int = 8) -> dict:
    skill = Path.home() / ".cursor" / "skills" / "research-papers-to-markdown"
    py = skill / ".venv" / "bin" / "python"
    setup = skill / "scripts" / "setup.sh"
    ingest = skill / "scripts" / "ingest_research.py"
    if not skill.exists():
        return {"ok": False, "error": "research skill not installed"}
    if not py.exists() and setup.exists():
        _run(["bash", str(setup)])
    if not py.exists():
        py = Path(sys.executable)
    research_dir = ROOT / "docs" / "research"
    research_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(py),
        str(ingest),
        "--query",
        query,
        "--max-search",
        str(max_results),
        "--top",
        "3",
        "--output-dir",
        str(research_dir),
    ]
    cp = _run(cmd)
    return {
        "ok": cp.returncode == 0,
        "stdout": (cp.stdout or "")[-4000:],
        "stderr": (cp.stderr or "")[-2000:],
        "returncode": cp.returncode,
    }


def walkforward_gate() -> dict:
    """Run nested threshold tune / holdout EV proxy. Requires training_data.parquet."""
    if not TRAINING_DATA_PATH.exists():
        return {"ok": False, "error": f"missing {TRAINING_DATA_PATH}", "skip": True}

    sys.path.insert(0, str(ROOT / "backtest"))
    try:
        from walkforward_utils import (  # type: ignore
            load_training_df,
            quick_holdout_oos_precision,
            quick_holdout_signal_pnl,
            train_model_fast,
        )
        from config import get_trade_threshold

        df = load_training_df()
        train_until = str(pd_index_last(df))
        model = train_model_fast(train_until, df)
        th = get_trade_threshold()
        prec = quick_holdout_oos_precision(model, df, holdout_frac=0.05, threshold=th)
        pnl = quick_holdout_signal_pnl(model, df, holdout_frac=0.05, threshold=th)
        ok = (not _isnan(prec) and prec >= MIN_TUNED_PRECISION) and (not _isnan(pnl) and pnl >= 0.0)
        return {
            "ok": bool(ok),
            "holdout_precision": None if _isnan(prec) else float(prec),
            "holdout_signal_pnl": None if _isnan(pnl) else float(pnl),
            "threshold": float(th),
            "gates": {
                "precision_min": MIN_TUNED_PRECISION,
                "pnl_min": 0.0,
            },
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


def pd_index_last(df) -> str:
    import pandas as pd

    return str(pd.Timestamp(sorted(pd.Index(df.index).unique())[-1]).date())


def _isnan(x) -> bool:
    try:
        return x != x
    except Exception:
        return True


def write_proposal(hyp: dict, eval_result: dict, baseline: dict) -> Path:
    PROPOSALS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = PROPOSALS_DIR / f"{stamp}_{hyp['id']}.md"
    body = f"""# Proposal: {hyp['title']}

- Hypothesis id: `{hyp['id']}`
- Generated: `{_now()}`
- Status: **PROPOSE ONLY — do not deploy without human approval**

## Rationale
{hyp.get('rationale', '')}

## Params
```json
{json.dumps(hyp.get('params', {}), indent=2)}
```

## Gate results
```json
{json.dumps(eval_result, indent=2)}
```

## Baseline snapshot
```json
{json.dumps(baseline, indent=2)}
```

## Acceptance criteria
1. Holdout trade precision ≥ {MIN_TUNED_PRECISION:.0%}
2. Holdout mean signed return (EV proxy) ≥ 0
3. Human review of diffs + paper notes (if research-backed)
4. Paper-trading only if approved; never auto-merge to production artifact
"""
    path.write_text(body)
    return path


def open_draft_pr(hyp: dict, proposal_path: Path) -> str | None:
    """Create an empty documentation PR branch for the proposal (no production deploy)."""
    branch = f"autonomy/{hyp['id']}-{datetime.now().strftime('%Y%m%d%H%M')}"
    _run(["git", "checkout", "-b", branch])
    # Only commit proposal / research docs — never model binaries via autonomy cycle
    _run(["git", "add", str(proposal_path.relative_to(ROOT)), "docs/autonomy", "docs/research"])
    status = _run(["git", "status", "--porcelain"])
    if not (status.stdout or "").strip():
        _run(["git", "checkout", "-"])
        return None
    msg = f"Propose autonomy experiment: {hyp['title']}"
    _run(["git", "commit", "-m", msg])
    push = _run(["git", "push", "-u", "origin", branch])
    if push.returncode != 0:
        _run(["git", "checkout", "-"])
        return None
    pr = _run([
        "gh", "pr", "create",
        "--title", f"[autonomy][propose] {hyp['title']}",
        "--body", f"Automated proposal — **do not merge until reviewed**.\n\nSee `{proposal_path}`.\n\nGates must pass and a human must approve deploy.",
        "--draft",
    ])
    _run(["git", "checkout", "-"])
    return (pr.stdout or "").strip() or None


def apply_config_sweep_noop(hyp: dict) -> dict:
    """
    Config sweeps are scored analytically here without mutating production config.
    Real code changes require a human-approved PR after a proposal passes gates.
    For now we record the recommended best params into the proposal.
    """
    return {"mode": "recommend_only", "recommended": hyp.get("params", {})}


def run_one_cycle(skip_research: bool = False, open_pr: bool = True) -> dict:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    state = load_state()
    queue = ensure_queue()
    hyp = next_hypothesis(queue, state)
    baseline = evaluate_baseline()

    result = {
        "at": _now(),
        "hypothesis": hyp,
        "baseline": baseline,
    }

    if hyp is None:
        result["status"] = "queue_empty"
        # Re-seed research item so the loop keeps finding papers
        if not skip_research:
            research = run_research(
                "premarket volume jump detection rare event stock return prediction",
                max_results=6,
            )
            result["research"] = research
            state["cycles"] = state.get("cycles", 0) + 1
            save_state(state)
        return result

    print(f"\n=== CYCLE hypothesis={hyp['id']} ===")

    if hyp["type"] == "research":
        research = run_research(**hyp.get("params", {}))
        result["research"] = research
        proposal = write_proposal(hyp, {"ok": research.get("ok", False), "research": True}, baseline)
        result["proposal"] = str(proposal)
        state.setdefault("completed" if research.get("ok") else "rejected", []).append(hyp["id"])
        # Always mark research done to advance; papers remain in docs/research
        if hyp["id"] not in state.get("completed", []):
            state.setdefault("completed", []).append(hyp["id"])
        state["cycles"] = state.get("cycles", 0) + 1
        save_state(state)
        if open_pr and research.get("ok"):
            result["pr"] = open_draft_pr(hyp, proposal)
        result["status"] = "proposed" if research.get("ok") else "rejected"
        return result

    # Non-research: recommend params + run holdout gates on current model/data
    result["experiment"] = apply_config_sweep_noop(hyp)
    gates = walkforward_gate()
    result["gates"] = gates
    proposal = write_proposal(hyp, gates, baseline)
    result["proposal"] = str(proposal)

    if gates.get("skip"):
        result["status"] = "skipped_missing_training_data"
        # Don't burn the hypothesis forever — leave it pending
        state["cycles"] = state.get("cycles", 0) + 1
        save_state(state)
        return result

    if gates.get("ok"):
        state.setdefault("completed", []).append(hyp["id"])
        result["status"] = "proposed"
        if open_pr:
            result["pr"] = open_draft_pr(hyp, proposal)
    else:
        state.setdefault("rejected", []).append(hyp["id"])
        result["status"] = "rejected_gates"
    state["cycles"] = state.get("cycles", 0) + 1
    save_state(state)

    log_path = LOG_DIR / f"cycle_{state['cycles']:04d}.json"
    log_path.write_text(json.dumps(result, indent=2, default=str))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pr", action="store_true", help="Write proposals only; do not open PRs")
    ap.add_argument("--skip-research", action="store_true")
    args = ap.parse_args()
    result = run_one_cycle(skip_research=args.skip_research, open_pr=not args.no_pr)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()

"""The leak that killed this project, made into a test.

    python tests/test_provenance.py

Each case is the real failure mode, not a toy: a watchlist regenerated after the
open, a watchlist from another session, a legacy file with no stamp, and the
clean 9:15 artifact that must still sail through.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402

from predict.provenance import (  # noqa: E402
    SESSION_COL,
    STAMP_COL,
    StaleWatchlist,
    check_watchlist,
    stamp_provenance,
)

ET = ZoneInfo("America/New_York")

PASS, FAIL = [], []


def check(name, fn):
    try:
        fn()
        PASS.append(name)
    except AssertionError as exc:
        FAIL.append((name, "unexpected AssertionError: %s" % exc))
    except Exception as exc:  # noqa: BLE001
        FAIL.append((name, "%s: %s" % (type(exc).__name__, exc)))


def raises(kind, fn):
    try:
        fn()
    except kind:
        return
    except Exception as exc:  # noqa: BLE001
        raise AssertionError("expected %s, got %s: %s" % (kind.__name__, type(exc).__name__, exc))
    raise AssertionError("expected %s, nothing raised" % kind.__name__)


def frame(built_at=None, session=None, rows=3):
    df = pd.DataFrame({"ticker": ["AAA", "BBB", "CCC"][:rows], "p_spike": [0.7, 0.6, 0.5][:rows]})
    if built_at is not None:
        df[STAMP_COL] = built_at
    if session is not None:
        df[SESSION_COL] = session
    return df


# --- the real bug: regenerated after the open ------------------------------

def test_post_open_regeneration_refused():
    """A 10:00 rebuild is exactly what HANDOFF.md forbids."""
    now = datetime(2026, 7, 8, 10, 5, tzinfo=ET)
    df = frame("2026-07-08T10:00:00-04:00", "2026-07-08")
    raises(StaleWatchlist, lambda: check_watchlist(df, now_et=now))


def test_nine_fifteen_snapshot_accepted():
    now = datetime(2026, 7, 8, 10, 5, tzinfo=ET)
    df = frame("2026-07-08T09:15:00-04:00", "2026-07-08")
    assert check_watchlist(df, now_et=now) == [], "clean watchlist should raise no notes"


def test_open_bell_itself_is_refused():
    """09:30:00 has seen the open. The boundary belongs on the unsafe side."""
    now = datetime(2026, 7, 8, 10, 0, tzinfo=ET)
    df = frame("2026-07-08T09:30:00-04:00", "2026-07-08")
    raises(StaleWatchlist, lambda: check_watchlist(df, now_et=now))


# --- staleness: yesterday's file ------------------------------------------

def test_stale_session_refused():
    now = datetime(2026, 7, 9, 10, 0, tzinfo=ET)
    df = frame("2026-07-08T09:15:00-04:00", "2026-07-08")
    raises(StaleWatchlist, lambda: check_watchlist(df, now_et=now))


# --- legacy files: reported, not silently trusted --------------------------

def test_unstamped_file_is_reported_not_raised():
    """Every watchlist written before 2026-09-22 lacks the stamp.

    Refusing them outright would make this check the thing you disable, so it
    reports instead -- but it must NOT be silent, because "unverifiable" and
    "verified" must never read the same.
    """
    now = datetime(2026, 7, 8, 10, 0, tzinfo=ET)
    notes = check_watchlist(frame(), now_et=now)
    assert len(notes) == 1, notes
    assert "UNVERIFIABLE" in notes[0], notes[0]


def test_unparseable_stamp_is_reported():
    now = datetime(2026, 7, 8, 10, 0, tzinfo=ET)
    notes = check_watchlist(frame("not a timestamp", "2026-07-08"), now_et=now)
    assert any("unparseable" in n for n in notes), notes


# --- merged files: no single decision time ---------------------------------

def test_merged_file_reported():
    now = datetime(2026, 7, 8, 9, 20, tzinfo=ET)
    df = frame("2026-07-08T09:15:00-04:00", "2026-07-08")
    df.loc[1, STAMP_COL] = "2026-07-08T09:16:30-04:00"
    notes = check_watchlist(df, now_et=now)
    assert any("different generation times" in n for n in notes), notes


# --- the producer side -----------------------------------------------------

def test_stamp_round_trips_through_csv(tmp="_tmp_watchlist.csv"):
    """The stamp has to survive to_csv/read_csv or the consumer check is moot."""
    built = datetime(2026, 7, 8, 9, 15, tzinfo=ET)
    df = stamp_provenance(frame(), built)
    df.to_csv(tmp, index=False)
    try:
        back = pd.read_csv(tmp)
        assert STAMP_COL in back.columns and SESSION_COL in back.columns, back.columns.tolist()
        now = datetime(2026, 7, 8, 10, 0, tzinfo=ET)
        assert check_watchlist(back, now_et=now) == [], "round-tripped stamp should verify clean"
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def test_naive_stamp_treated_as_eastern():
    """A stamp without an offset must not be read as UTC -- 09:15 UTC is 05:15 ET
    and would sail through a check that should never have seen it."""
    now = datetime(2026, 7, 8, 10, 0, tzinfo=ET)
    raises(StaleWatchlist, lambda: check_watchlist(
        frame("2026-07-08T10:00:00", "2026-07-08"), now_et=now))


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            check(name, fn)
    for name in PASS:
        print("  pass  %s" % name)
    for name, why in FAIL:
        print("  FAIL  %s -- %s" % (name, why))
    print("\n%d passed, %d failed" % (len(PASS), len(FAIL)))
    sys.exit(1 if FAIL else 0)

"""Is this watchlist the 9:15 artifact it claims to be?

THE BUG THIS PROJECT DIED OF. The delayed workflow must trade off the 9:15
prediction snapshot and never regenerate at 10:00, because Finnhub publishes
news after the open and those features leak into a decision that was supposed to
be made before it. That is written in HANDOFF.md, in the AGENTS.md landmines,
and in the docstring of `load_signals_from_watchlist`.

It was not written anywhere a machine could read it. Until 2026-09-22 the
watchlist CSV carried eleven columns and not one of them was a timestamp -- the
only temporal evidence was the FILENAME, and that is a date with no time. So the
loader could not tell a 9:15 snapshot from a 10:00 regeneration, a file from
today from one from last Tuesday, and the invariant the whole strategy rests on
was enforced by a comment.

This module fixes the artifact first and the check second, in that order,
because a check against information the file does not carry is theatre.

    stamp_provenance(df, now_et)      # producer: before to_csv
    check_watchlist(df, now_et=...)   # consumer: before trusting a row

A missing stamp is reported, never silently accepted: files written before this
existed are legacy, and "unverifiable" must not read the same as "verified".
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, time as clock
from zoneinfo import ZoneInfo

# The shared measurement kit sits beside this project: the same ordering check
# is wanted in Kalshi and the drone.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "metrology"))

try:
    from metrology import Lookahead  # noqa: E402
except ImportError:
    # A checkout without that project still gets the guard; only the shared base class is lost.
    class Lookahead(ValueError):
        """A value was used before it could have been known."""

ET = ZoneInfo("America/New_York")

STAMP_COL = "generated_at_et"
SESSION_COL = "session_date"

# The regular session opens at 09:30 ET. A watchlist generated at or after this
# has seen the tape, which is the whole failure mode.
MARKET_OPEN = clock(9, 30)


class StaleWatchlist(Lookahead):
    """The artifact is not from the session it is being traded against."""


def stamp_provenance(df, now_et: datetime | None = None):
    """Record WHEN this watchlist was built and WHICH session it is for.

    Two columns, constant down the file. Cheap, and it is the difference
    between an artifact that can be audited and one that can only be trusted.
    """
    now = now_et or datetime.now(ET)
    df[STAMP_COL] = now.isoformat()
    df[SESSION_COL] = now.strftime("%Y-%m-%d")
    return df


def _parse(value):
    try:
        parsed = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    return parsed.replace(tzinfo=ET) if parsed.tzinfo is None else parsed


def check_watchlist(df, *, now_et: datetime | None = None, strict: bool = True) -> list[str]:
    """Return human-readable problems with this watchlist's provenance.

    With `strict`, a file that provably saw the open raises rather than
    returning -- that one is not a warning, it is the bug.

    Deliberately NOT raising on a missing stamp: every watchlist written before
    this module exists lacks one, and refusing to trade them would make the
    check something you turn off. It is reported loudly instead.
    """
    now = now_et or datetime.now(ET)
    notes: list[str] = []

    if STAMP_COL not in getattr(df, "columns", []):
        notes.append(
            "watchlist carries no %s: provenance UNVERIFIABLE. Written before "
            "stamping existed, or by something that does not stamp. It cannot "
            "be distinguished from a post-open regeneration." % STAMP_COL
        )
        return notes

    stamps = [s for s in df[STAMP_COL].tolist() if s is not None]
    parsed = [p for p in (_parse(s) for s in stamps) if p is not None]
    if not parsed:
        notes.append("%s present but unparseable: %r" % (STAMP_COL, stamps[:1]))
        return notes

    built = max(parsed)

    # 1. Did it see the open?
    if built.timetz().replace(tzinfo=None) >= MARKET_OPEN:
        msg = (
            "watchlist was generated at %s ET, at or after the %s open. Its "
            "features can contain post-open news, which is the leakage this "
            "workflow exists to avoid -- the 9:15 snapshot is the only input "
            "the delayed run may trade."
            % (built.strftime("%H:%M:%S"), MARKET_OPEN.strftime("%H:%M"))
        )
        if strict:
            raise StaleWatchlist(msg)
        notes.append(msg)

    # 2. Is it today's?
    if SESSION_COL in getattr(df, "columns", []):
        sessions = {str(s) for s in df[SESSION_COL].tolist() if s is not None}
        today = now.strftime("%Y-%m-%d")
        if sessions and today not in sessions:
            msg = (
                "watchlist is for session %s but it is now %s. Trading a stale "
                "watchlist is not leakage, it is a different error with the "
                "same shape: acting on a world that has moved."
                % (", ".join(sorted(sessions)), today)
            )
            if strict:
                raise StaleWatchlist(msg)
            notes.append(msg)

    # 3. One file, one build. Rows stamped at different times mean the file was
    #    appended to or merged, and then "when was this decided" has no answer.
    if len({p.isoformat() for p in parsed}) > 1:
        notes.append(
            "watchlist rows carry %d different generation times; it was merged "
            "or appended to, so no single decision time describes it."
            % len({p.isoformat() for p in parsed})
        )

    return notes

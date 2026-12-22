"""Offline checks for bot/. Run: python tests/test_bot.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bot"))
import pipeline as P  # noqa: E402


def fake(n=140, seed=1):
    r = np.random.default_rng(seed)
    ix = pd.bdate_range("2026-01-02", periods=n)
    k = len(P.SYMBOLS)
    C = pd.DataFrame(50 * np.exp(r.normal(0, .02, (n, k)).cumsum(0)), ix, P.SYMBOLS)
    O = C.shift(1).fillna(50) * (1 + r.normal(0, .01, (n, k)))
    H, L = np.maximum(O, C) * 1.01, np.minimum(O, C) * .99
    V = pd.DataFrame(r.uniform(1e6, 2e6, (n, k)), ix, P.SYMBOLS)
    return dict(O=O, H=H, L=L, C=C, V=V), pd.Series(r.uniform(12, 30, n), ix)


def test_live_row_equals_training_row():
    """THE leak test: a row must not change when that day's outcome is hidden."""
    b, vix = fake()
    full = P.features(b, vix)
    for i in (-1, -7, -30):
        d = b["C"].index[i]
        past = {k: v[v.index < d] for k, v in b.items()}
        live = P.features(P.add_today(past, str(d.date()), b["O"].loc[d]), vix[vix.index < d])
        assert live.loc[d].notna().all().all()
        pd.testing.assert_frame_equal(live.loc[d], full.loc[d], check_exact=False, rtol=1e-9)


def test_leak_test_can_fail():
    """Same check against the old bug (today's VIX close); it has to notice."""
    b, vix = fake()
    d = b["C"].index[-1]
    leaky = P.features(b, vix.shift(-1))
    clean = P.features(P.add_today({k: v[v.index < d] for k, v in b.items()}, str(d.date()), b["O"].loc[d]), vix[vix.index < d])
    assert not np.allclose(leaky.loc[d, "vix"], clean.loc[d, "vix"])


def test_bracket_stop_first():
    b, _ = fake(40)
    d, s = b["O"].index[-1], P.STOCKS[0]
    for k, v in dict(O=100, H=105, L=95, C=101).items():
        b[k].loc[d, s] = v
    y = P.labels(b).loc[(d, s)]
    assert y["long"] == -P.BRACKET and y["short"] == -P.BRACKET
    b["L"].loc[d, s] = 99
    y = P.labels(b).loc[(d, s)]
    assert y["long"] == P.BRACKET and y["short"] == -P.BRACKET


def test_pick_rules():
    p = pd.DataFrame({"edge": [.001, .01, -.02, .005, .004]}, index=list("abcde"))
    assert list(P.pick(p, 15).index) == ["c", "b", "d"]
    assert list(P.pick(p, 15)["side"]) == ["short", "long", "long"]
    assert P.pick(p, 25).empty and P.pick(p, float("nan")).empty


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)

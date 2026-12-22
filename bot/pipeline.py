"""Features, model and walk-forward test for the spike bot (rebuilt 2026-12-22).

One function, `features`, serves training AND live. The old code had two, and they
drifted: live scored yesterday's row as today's, while training saw today's VIX,
Treasury and sector closes. Here "today" is just one more row holding only an Open,
so a feature that needs today's close comes out NaN instead of quietly working.
tests/test_bot.py checks exactly that.

No news and no earnings inputs, on purpose: Finnhub returns at most 250 headlines per
request (a month of NVDA was its last two days), and its earnings dates are fiscal
quarter ends, weeks before the numbers were public.
"""
from __future__ import annotations

import io
import os
import time

import numpy as np
import pandas as pd
import requests

SECTORS = {
    "XLK": "NVDA AAPL MSFT GOOGL AMZN META TSLA PLTR SNOW GME AMC ANET CRWD NET",
    "SMH": "AMD MU AVGO QCOM MRVL ARM SMCI INTC ON",
    "QTUM": "IONQ RGTI", "XLF": "SOFI JPM GS COIN HOOD XYZ",
    "XBI": "MRNA BNTX CRSP DXCM ISRG VRTX", "XLE": "XOM CVX OXY FSLR ENPH",
    "XLY": "NFLX DIS NKE BABA JD", "XLI": "RIVN LCID LI BA CAT",
}
SECTOR_OF = {t: etf for etf, names in SECTORS.items() for t in names.split()}
STOCKS = list(SECTOR_OF)
MARKET = ["SPY", "TLT", "UUP", "GLD", "USO"]
SYMBOLS = STOCKS + list(SECTORS) + MARKET
START = "2019-01-01"

SPIKE_FLOOR, SPIKE_MULT = 0.03, 1.5
BRACKET = 0.04          # take-profit and stop, both sides
COST = 0.0015           # assumed round trip
MAX_PICKS = 3
VIX_MAX = 25.0

DATA = "https://data.alpaca.markets/v2/stocks"
VIX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"


def headers(label: str = "open") -> dict:
    s = "_DELAYED" if label == "delayed" else ""
    return {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY" + s],
            "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY" + s]}


def get(url, **kw):
    for attempt in range(4):
        r = requests.get(url, timeout=30, **kw)
        if r.status_code not in (429, 500, 502, 503, 504):
            break
        time.sleep(2 ** attempt)
    r.raise_for_status()
    return r


def load_bars(end: str, start: str = START) -> dict[str, pd.DataFrame]:
    """Daily bars strictly BEFORE `end`, as {'O','H','L','C','V'} date x symbol tables."""
    # A bare date as `end` counts as "through that day", which the free plan refuses (403).
    rows, token = [], None
    while True:
        p = dict(symbols=",".join(SYMBOLS), timeframe="1Day", start=start, end=f"{end}T00:00:00Z",
                 adjustment="all", feed="sip", limit=10000)
        if token:
            p["page_token"] = token
        j = get(f"{DATA}/bars", params=p, headers=headers()).json()
        for sym, bars in (j.get("bars") or {}).items():
            rows += [(b["t"][:10], sym, b["o"], b["h"], b["l"], b["c"], b["v"]) for b in bars]
        token = j.get("next_page_token")
        if not token:
            break
    d = pd.DataFrame(rows, columns=["date", "sym", *"OHLCV"])
    d["date"] = pd.to_datetime(d["date"])
    d = d[d.date < pd.Timestamp(end)]
    return {k: d.pivot(index="date", columns="sym", values=k).reindex(columns=SYMBOLS).astype(float)
            for k in "OHLCV"}


def load_vix(end: str) -> pd.Series:
    v = pd.read_csv(io.StringIO(get(VIX_URL).text))
    s = pd.Series(v["CLOSE"].astype(float).values, index=pd.to_datetime(v["DATE"], format="%m/%d/%Y"))
    return s[s.index < pd.Timestamp(end)]


def premarket_prices(today: str) -> pd.Series:
    """Latest trade from TODAY per symbol. IEX is live but thin, so fill gaps from the
    15-minute-delayed consolidated feed. A symbol with no trade today is left out."""
    out = {}
    for feed in ("iex", "delayed_sip"):
        need = [s for s in SYMBOLS if s not in out]
        if not need:
            break
        j = get(f"{DATA}/trades/latest", params=dict(symbols=",".join(need), feed=feed), headers=headers()).json()
        out.update({s: t["p"] for s, t in (j.get("trades") or {}).items() if t["t"][:10] == today})
    return pd.Series(out, dtype=float)


def add_today(bars: dict, today: str, opens: pd.Series) -> dict:
    """Append today with an Open only. Everything else about today is unknown."""
    row = pd.Timestamp(today)
    out = {}
    for k, df in bars.items():
        new = pd.DataFrame(np.nan, index=[row], columns=df.columns)
        if k == "O":
            new.loc[row] = opens.reindex(df.columns)
        out[k] = pd.concat([df[df.index < row], new]).astype(float)
    return out


def features(b: dict, vix: pd.Series) -> pd.DataFrame:
    """Long table indexed (date, sym). Row D uses closes up to D-1 and the open of D."""
    O, H, L, C, V = (b[k] for k in "OHLCV")
    pc = C.shift(1)
    ret = C.pct_change(fill_method=None)
    intra = C / O - 1
    gap = O / pc - 1
    absavg = intra.abs().rolling(20, min_periods=15).mean().shift(1)
    vol = ret.rolling(20, min_periods=15).std()
    up = ret.clip(lower=0).ewm(alpha=1 / 14, min_periods=14).mean()
    dn = (-ret.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14).mean()
    wide = {
        "gap": gap, "gap_z": gap / absavg, "absavg": absavg,
        "ret1": ret.shift(1), "ret5": C.pct_change(5, fill_method=None).shift(1),
        "ret10": C.pct_change(10, fill_method=None).shift(1), "intra1": intra.shift(1),
        "range1": ((H - L) / C).shift(1), "rsi": (up / (up + dn)).shift(1),
        "ema_dist": (C / C.ewm(span=10).mean() - 1).shift(1), "vol20": vol.shift(1),
        "vol_ratio": (vol / vol.rolling(60, min_periods=30).mean()).shift(1),
        "volume_ratio": (V / V.rolling(10, min_periods=5).mean()).shift(1),
    }
    f = pd.DataFrame({k: w[STOCKS].stack(future_stack=True) for k, w in wide.items()})
    f.index.names = ["date", "sym"]
    day, sec = f.index.get_level_values(0), f.index.get_level_values(1).map(SECTOR_OF)
    key = pd.MultiIndex.from_arrays([day, sec])
    for k in ("gap", "ret1", "ret5"):
        f["sector_" + k] = wide[k][list(SECTORS)].stack(future_stack=True).reindex(key).values
        f["spy_" + k] = wide[k]["SPY"].reindex(day).values
    for s in MARKET[1:]:
        f[s.lower() + "_ret1"] = wide["ret1"][s].reindex(day).values
    f["market_gap"] = gap[STOCKS].mean(axis=1).reindex(day).values
    # Last VIX close BEFORE the day, by date rather than by row, so a CBOE lag cannot shift it.
    days = pd.DatetimeIndex(O.index)
    pos = vix.index.searchsorted(days, side="left") - 1
    v = pd.DataFrame({"vix": vix.values, "vix_chg1": vix.pct_change().values, "vix_chg5": vix.pct_change(5).values})
    v = v.reindex(pos).set_index(days)
    for k in v:
        f[k] = v[k].reindex(day).values
    f["dow"] = day.dayofweek
    return f


def labels(b: dict) -> pd.DataFrame:
    """What happened from open to close. Never joined to features before the split."""
    O, H, L, C = (b[k][STOCKS] for k in "OHLC")
    r = C / O - 1
    thr = (r.abs().rolling(20, min_periods=15).mean().shift(1) * SPIKE_MULT).clip(lower=SPIKE_FLOOR)
    # +/-4% bracket; if both sides were touched assume the stop came first.
    lng = r.where(H / O - 1 < BRACKET, BRACKET).where(L / O - 1 > -BRACKET, -BRACKET)
    sht = (-r).where(L / O - 1 > -BRACKET, BRACKET).where(H / O - 1 < BRACKET, -BRACKET)
    y = pd.DataFrame({k: w.stack(future_stack=True) for k, w in
                      dict(ret=r, spike=(r.abs() >= thr).astype(float).where(r.notna()), long=lng, short=sht).items()})
    y.index.names = ["date", "sym"]
    return y


PARAMS = dict(n_estimators=250, max_depth=4, learning_rate=0.04, subsample=0.7, colsample_bytree=0.6,
              min_child_weight=30, reg_lambda=5.0, tree_method="hist", random_state=42)


class Model:
    """Spike chance, direction given a big move, and size. Fixed settings, not tuned on results."""

    def fit(self, X, y, jobs=4):
        import xgboost as xgb
        big = y["ret"].abs() >= 0.01
        self.spike = xgb.XGBClassifier(**PARAMS, n_jobs=jobs).fit(X, y["spike"].astype(int))
        self.up = xgb.XGBClassifier(**PARAMS, n_jobs=jobs).fit(X[big], (y["ret"][big] > 0).astype(int))
        self.size = xgb.XGBRegressor(**PARAMS, n_jobs=jobs).fit(X, y["ret"].abs())
        return self

    def predict(self, X):
        o = pd.DataFrame(index=X.index)
        o["p_spike"] = self.spike.predict_proba(X)[:, 1]
        o["p_up"] = self.up.predict_proba(X)[:, 1]
        o["edge"] = np.maximum(self.size.predict(X), 0) * (2 * o["p_up"] - 1)
        return o

    def save(self, folder):
        for k in ("spike", "up", "size"):
            getattr(self, k).save_model(os.path.join(folder, f"{k}.json"))

    @classmethod
    def load(cls, folder):
        import xgboost as xgb
        m = cls()
        for k, c in (("spike", xgb.XGBClassifier), ("up", xgb.XGBClassifier), ("size", xgb.XGBRegressor)):
            o = c()
            o.load_model(os.path.join(folder, f"{k}.json"))
            setattr(m, k, o)
        return m


def pick(pred: pd.DataFrame, vix: float) -> pd.DataFrame:
    """One day's trades: up to three, largest expected move after costs. None in a panic."""
    if not vix < VIX_MAX:
        return pred.iloc[:0].assign(side=[])
    p = pred[pred["edge"].abs() > COST]
    p = p.reindex(p["edge"].abs().sort_values(ascending=False).index).head(MAX_PICKS)
    return p.assign(side=np.where(p["edge"] > 0, "long", "short"))


def usable(f, y):
    ok = f.notna().all(axis=1) & y.notna().all(axis=1)
    return f[ok], y[ok]


def _fold(a):
    f, y, lo, hi = a
    d = f.index.get_level_values(0)
    te = (d >= lo) & (d < hi)
    p = Model().fit(f[d < lo], y[d < lo], jobs=2).predict(f[te])
    return p.join(y[te]).assign(vix=f.loc[te, "vix"])


def walk_forward(b, vix, start="2023-01-01", workers=8):
    """Refit each quarter on the past only, then trade the next quarter unseen."""
    from concurrent.futures import ProcessPoolExecutor
    f, y = usable(features(b, vix), labels(b))
    e = [*pd.date_range(start, f.index[-1][0], freq="QS"), pd.Timestamp("2100-01-01")]
    with ProcessPoolExecutor(workers) as ex:
        return pd.concat(ex.map(_fold, [(f, y, lo, hi) for lo, hi in zip(e, e[1:])]))


def report(w: pd.DataFrame) -> dict:
    from sklearn.metrics import roc_auc_score as auc
    sp = w[w["spike"] == 1]
    t = pd.concat([pick(g, g["vix"].iloc[0]) for _, g in w.groupby(level=0)])
    t["net"] = np.where(t["side"] == "long", t["long"], t["short"]) - COST
    # Resample whole days: same-day picks move together and are not separate evidence.
    day = t.groupby(level=0)["net"].mean()
    boot = np.random.default_rng(0).choice(day.values, (4000, len(day))).mean(axis=1)
    return {
        "days_tested": int(w.index.get_level_values(0).nunique()), "days_traded": len(day), "trades": len(t),
        "spike_auc": round(auc(w["spike"], w["p_spike"]), 3),
        "direction_auc": round(auc(sp["ret"] > 0, sp["p_up"]), 3),
        "net_pct_per_trade": round(day.mean() * 100, 3),
        "low95": round(np.quantile(boot, .025) * 100, 3), "high95": round(np.quantile(boot, .975) * 100, 3),
        "win_rate": round((t["net"] > 0).mean(), 3), "share_long": round((t["side"] == "long").mean(), 3),
        "by_year": (day.groupby(day.index.year).mean() * 100).round(3).to_dict(),
        "all_stocks_long_pct": round((w["long"].mean() - COST) * 100, 3),
    }

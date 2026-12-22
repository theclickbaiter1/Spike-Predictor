"""Rerun: python run.py  (reads data/, which fetch.sh fills). Rules are in PLAN.md."""
import json, numpy as np, pandas as pd, pathlib as pl
D = pl.Path(__file__).parent / "data"
CUT, END = pd.Timestamp("2020-12-31"), pd.Timestamp("2026-12-21")  # last complete day in every file
rng = np.random.default_rng(0)

def yahoo(n):
    r = json.load(open(D / f"y_{n}.json"))["chart"]["result"][0]; q = r["indicators"]["quote"][0]
    d = pd.DataFrame({"o": q["open"], "c": q["close"]}, index=pd.to_datetime(r["timestamp"], unit="s", utc=True)
                     .tz_convert("America/New_York").normalize().tz_localize(None))
    a = r["indicators"].get("adjclose")
    d["a"] = a[0]["adjclose"] if a else d.c
    d = d[~d.index.duplicated()].dropna()
    # overnight = previous close to open (dividends included); intraday = open to close
    d["intra"] = d.c / d.o - 1
    d["ret"] = d.a.pct_change()
    d["night"] = (1 + d.ret) / (1 + d.intra) - 1
    return d[:END]
def cboe(n):
    d = pd.read_csv(D / f"{n}.csv"); s = d.set_index(pd.to_datetime(d.DATE)).iloc[:, -1]
    return s[:END]

spy, svxy = yahoo("SPY"), yahoo("SVXY")
tb = pd.read_csv(D / "TB3.csv", index_col=0, parse_dates=True).iloc[:, 0].astype(float)
def cash(idx, fee=0.0):
    y = tb.reindex(idx.union(tb.index)).ffill().reindex(idx).shift(1).bfill() / 100 - fee
    return y * idx.to_series().diff().dt.days.fillna(1) / 365

def simulate(px, target, cost, band=0.0, monthly=False, wipe=None, cashfee=0.0014):
    """target[t] = weight decided at close t; traded at open t+1. Returns daily net returns, trades, held weight."""
    idx = px.index; rf = cash(idx, cashfee).values
    T = target.reindex(idx).values; night, intra = px.night.values, px.intra.values
    w = 0.0; last = None; out = np.zeros(len(idx)); trades = 0; held = np.zeros(len(idx))
    mon = idx.month.values
    for i in range(1, len(idx)):
        held[i-1] = w
        n = wipe[1] if (wipe and idx[i] == wipe[0]) else night[i]
        g = 1 + w * n + (1 - w) * rf[i]; w = w * (1 + n) / g
        t = T[i-1]; new = w
        if not np.isnan(t):
            if band: new = t if abs(t - w) > band else w
            elif t != last or (monthly and mon[i] != mon[i-1]): new = t
            last = t
        if abs(new - w) > 1e-9:
            g *= 1 - cost * abs(new - w); trades += 1; w = new
        n2 = 0.0 if (wipe and idx[i] == wipe[0]) else intra[i]
        g2 = 1 + w * n2; w = w * (1 + n2) / g2
        out[i] = g * g2 - 1
    held[-1] = w
    return pd.Series(out, idx), trades, pd.Series(held, idx)

def monthly(r): return (1 + r).resample("ME").prod() - 1
def stats(r, rf):
    n = len(r); yrs = (r.index[-1] - r.index[0]).days / 365.25
    e = (1 + r).cumprod(); c = e.iloc[-1] ** (1 / yrs) - 1; x = r - rf
    dd = (e / e.cummax().clip(lower=1) - 1).min()
    yr = (1 + r).groupby(r.index.year).prod() - 1
    return dict(cagr=c, vol=r.std() * 252**.5, sharpe=x.mean() / r.std() * 252**.5, dd=dd,
                worstyr=f"{yr.min():.1%} ({yr.idxmin()})", worstday=f"{r.min():.1%} ({r.idxmin().date()})")
def boot(m, ms, mrf, B=5000, L=6):
    """95% ranges: yearly return, Sharpe minus SPY's, and alpha at equal beta. Same months for all three."""
    m, ms, mrf = (z.values for z in (m, ms, mrf)); n = len(m); L = min(L, n)
    st = rng.integers(0, n - L + 1, (B, -(-n // L))); ix = (st[..., None] + np.arange(L)).reshape(B, -1)[:, :n]
    x, y = m[ix] - mrf[ix], ms[ix] - mrf[ix]
    sh = lambda z: z.mean(-1) / z.std(-1) * 12**.5
    beta = ((x - x.mean(1, keepdims=True)) * (y - y.mean(1, keepdims=True))).mean(1) / y.var(1)
    al = 12 * (x.mean(1) - beta * y.mean(1)); c = np.exp(np.log1p(m[ix]).mean(1) * 12) - 1
    x0, y0 = m - mrf, ms - mrf; b0 = np.cov(x0, y0, ddof=0)[0, 1] / y0.var()
    q = lambda z: tuple(np.percentile(z, [2.5, 97.5]))
    return dict(beta=b0, alpha=12 * (x0.mean() - b0 * y0.mean()), alpha_ci=q(al), cagr_ci=q(c),
                dSharpe=sh(x0) - sh(y0), dSharpe_ci=q(sh(x) - sh(y)))

vix, v3 = cboe("VIX"), cboe("VIX3M")
v3y = yahoo("VIX3M").c; v3 = pd.concat([v3y[:v3.index[0] - pd.Timedelta(days=1)], v3])
on = pd.concat([vix, v3], axis=1, keys=["v", "v3"]).dropna(); on = (on.v < on.v3).astype(float)
XIV = (pd.Timestamp("2018-02-06"), 4.22 / 99.0 - 1); HALF = pd.Timestamp("2018-02-27")
def sv_target(sig, x=.20):
    s = sig.reindex(svxy.index).ffill(); return s * np.where(s.index < HALF, x, 2 * x)
def index_net(s): r = s.pct_change(); return r - 0.005 * r.index.to_series().diff().dt.days / 365

V = {}
# Yahoo has 95 wrong PUT closes against Cboe's own file (a false -28% day in 2020), so it is used only before 2007
put = pd.concat([yahoo("PUT").c[:"2007-01-02"], cboe("PUT")["2007-01-03":]]); V["1 PUT"] = (index_net(put)["1996-08-05":], 1)
V["2 BXM"] = (index_net(cboe("BXM"))["2002-03-25":], 1)
r, n, h3 = simulate(svxy, sv_target(on), .001, monthly=True, wipe=XIV); V["3 SHORTVOL"] = (r["2011-10-06":], n)
forced = on.copy(); forced["2018-02-02":"2018-02-05"] = 1
r, n, hf = simulate(svxy, sv_target(forced), .001, monthly=True, wipe=XIV); V["3b forced on 2018-02-05"] = (r["2011-10-06":], n)
rv = spy.ret.rolling(21).std() * 252**.5
r, n, h4 = simulate(spy, (.12 / rv).clip(upper=1), .0005, band=.10); V["4 VOLTARGET"] = (r["1993-03-04":], n)
r, n, h5 = simulate(spy, on["2007-12-03":], .0005); V["5 SWITCH"] = (r["2007-12-04":], n)

def report(name, r, trades=None):
    r = r.dropna(); s = spy.ret.reindex(r.index); rf = cash(r.index)
    for lab, a, b in (("dev ", None, CUT), ("held", CUT + pd.Timedelta(days=1), END)):
        x, y, f = r[a:b], s[a:b], rf[a:b]
        if len(x) < 60: continue
        p, q = stats(x, f), stats(y, f); k = boot(monthly(x), monthly(y), monthly(f))
        print(f"{name:24s}{lab} {x.index[0].date()}..{x.index[-1].date()} | ret {p['cagr']:.1%} [{k['cagr_ci'][0]:.1%},{k['cagr_ci'][1]:.1%}] vol {p['vol']:.1%} Sh {p['sharpe']:.2f} DD {p['dd']:.1%} yr {p['worstyr']} day {p['worstday']}"
              f"\n{'':28s} SPY ret {q['cagr']:.1%} vol {q['vol']:.1%} Sh {q['sharpe']:.2f} DD {q['dd']:.1%} yr {q['worstyr']} day {q['worstday']} | cash {(1+f).prod()**(365.25/(f.index[-1]-f.index[0]).days)-1:.1%}"
              f"\n{'':28s} beta {k['beta']:.2f} alpha {k['alpha']:.1%} [{k['alpha_ci'][0]:.1%},{k['alpha_ci'][1]:.1%}] dSharpe {k['dSharpe']:.2f} [{k['dSharpe_ci'][0]:.2f},{k['dSharpe_ci'][1]:.2f}] | $1000: {1000*p['cagr']:.0f}/{1000*p['cagr']*(.7 if p['cagr']>0 else 1):.0f} after tax; SPY {1000*q['cagr']:.0f}/{800*q['cagr']:.0f}")
    if trades: print(f"{'':28s} trades/yr {trades/((r.index[-1]-r.index[0]).days/365.25):.1f}")
if __name__ == "__main__":
    import sys
    held = "--held" in sys.argv   # the development look comes first; --held opens the later data
    for k, (r, n) in V.items(): report(k, r if held else r[:CUT], n)
    print("\nVIX, VIX3M around Feb 2018:"); print(pd.concat([vix, v3, h3, hf], axis=1)["2018-01-31":"2018-02-08"])
    print(svxy.loc["2018-02-01":"2018-02-08", ["o", "c", "night", "ret"]])
    print("share of days invested, 3 and 5:", on[svxy.index[0]:].mean().round(3), on["2007-12-03":].mean().round(3))
    r, _, _ = simulate(svxy[:CUT], pd.Series(1.0, svxy.index), .001, wipe=XIV); print("100% in -1x fund, day after 2018-02-05:", r["2018-02-06"])
    if held:
        for n in ("PBP", "WTPI", "XYLD", "SVIX"): report("fund " + n, yahoo(n).ret.dropna())

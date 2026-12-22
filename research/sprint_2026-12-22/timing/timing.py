"""Timing patterns in SPY/TLT. Rules are in PLAN.md.
  python timing.py dev    development period only; writes the choice to choice.json
  python timing.py all    both periods, blocks, break-even cost, open-price check
Downloads are cached in data/ (delete it to refresh)."""
import io, json, sys
from pathlib import Path
import numpy as np, pandas as pd, requests
from dotenv import dotenv_values

HERE = Path(__file__).parent
CACHE = HERE / "data"; CACHE.mkdir(exist_ok=True)
DEV_END, END, COMMON = "2020-12-31", "2026-11-30", "2002-09-01"
COST = 0.0005
NAMES = ["V1 overnight", "V2 turn of month", "V3 bounce", "V4 TLT month-end", "V5 relay"]


def cached(name, fn):
    f = CACHE / f"{name}.parquet"
    if not f.exists():
        fn().to_parquet(f)
    return pd.read_parquet(f)


def yahoo(sym):
    r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}", timeout=60,
                     params=dict(period1=0, period2=1798700000, interval="1d", events="div,split"),
                     headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    j = r.json()["chart"]["result"][0]
    day = lambda ts: pd.to_datetime(ts, unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    q = j["indicators"]["quote"][0]
    d = pd.DataFrame({k[0].upper(): q[k] for k in ("open", "high", "low", "close")}, index=day(j["timestamp"]))
    dv = j["events"].get("dividends", {}).values()
    s = pd.Series([x["amount"] for x in dv], index=day([x["date"] for x in dv])).groupby(level=0).sum()
    assert s.index.isin(d.index).all(), "dividend on a day with no price"
    d["D"] = s.reindex(d.index).fillna(0.0)
    return d.dropna(subset=["C"]).groupby(level=0).last()


def alpaca(sym):
    env = dotenv_values(HERE.parents[2] / ".env")
    h = {"APCA-API-KEY-ID": env["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": env["ALPACA_SECRET_KEY"]}
    rows, tok = [], None
    while True:
        p = dict(symbols=sym, timeframe="1Day", start="2016-01-01", end=f"{END}T23:59:00Z",
                 adjustment="split", feed="sip", limit=10000)
        if tok: p["page_token"] = tok
        r = requests.get("https://data.alpaca.markets/v2/stocks/bars", params=p, headers=h, timeout=60)
        r.raise_for_status(); j = r.json()
        rows += [(b["t"][:10], b["o"], b["c"]) for b in j["bars"][sym]]
        tok = j.get("next_page_token")
        if not tok: break
    d = pd.DataFrame(rows, columns=["d", "O", "C"]); d.index = pd.to_datetime(d.pop("d"))
    return d


def tbill():
    r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3", timeout=60); r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text), na_values="."); d.columns = ["d", "r"]
    return d.assign(d=pd.to_datetime(d.d)).set_index("d").dropna()


def load(end):
    spy, tlt = cached("SPY", lambda: yahoo("SPY"))[:end], cached("TLT", lambda: yahoo("TLT"))[:end]
    rf = cached("DTB3", tbill)["r"].reindex(spy.index, method="ffill") / 100
    return spy, tlt.reindex(spy.index), rf


def segments(d, opens=None):
    """Overnight return (with the dividend) and daytime return."""
    o = d.O if opens is None else opens.reindex(d.index).fillna(d.O)
    return (o + d.D) / d.C.shift() - 1, d.C / o - 1


def month_pos(idx):
    """+1,+2.. from the month's start and -1,-2.. from its end. Final month must be whole."""
    s = pd.Series(1, index=idx); g = s.groupby(idx.to_period("M"))
    return g.cumsum().values, -(g.transform("sum") - g.cumsum() + 1).values


def holdings(spy, tlt):
    """{variant: {asset: (held overnight INTO day t, held during day t)}}"""
    n = len(spy); up, dn = month_pos(spy.index); f, t = np.zeros(n, bool), np.ones(n, bool)
    tom = (dn == -1) | (up <= 3); tme = dn >= -5
    has = tlt.C.shift().notna().values
    c = spy.C; ch = c.diff()
    ru = ch.clip(lower=0).ewm(alpha=.5, adjust=False).mean(); rd = (-ch).clip(lower=0).ewm(alpha=.5, adjust=False).mean()
    rsi = 100 - 100 / (1 + ru / rd.replace(0, 1e-12))
    buy = ((c > c.rolling(200).mean()) & (rsi < 10)).values; out = (c > c.rolling(5).mean()).values
    on, dy, h = f.copy(), f.copy(), False
    for i in range(1, n):          # yesterday's close decides, today's open fills
        on[i] = h
        h = (not out[i-1]) if h else bool(buy[i-1])
        dy[i] = h
    relay_t = (dn >= -5) & (dn <= -2) & has
    return {NAMES[0]: {"SPY": (t, f)}, NAMES[1]: {"SPY": (tom, tom)}, NAMES[2]: {"SPY": (on, dy)},
            NAMES[3]: {"TLT": (tme & has, tme & has)}, NAMES[4]: {"TLT": (relay_t, relay_t), "SPY": (tom, tom)}}


def simulate(h, seg, rf, cost=COST, credit=True):
    """Daily returns, one-way trades per day, share of overnight periods invested."""
    idx = rf.index; ro = np.zeros(len(idx)); rd = np.zeros(len(idx)); sides = np.zeros(len(idx)); any_on = np.zeros(len(idx), bool)
    for a, (on, dy) in h.items():
        o, d = seg[a]
        ro += np.where(on, o.fillna(0), 0); rd += np.where(dy, d.fillna(0), 0); any_on |= on
        nxt = np.append(on[1:], dy[-1])
        sides += (on != dy).astype(int) + (dy != nxt).astype(int)
    days = pd.Series(idx, index=idx).diff().dt.days.fillna(0)
    if credit: ro += np.where(any_on, 0, (rf.shift().fillna(0) * days / 360).values)
    r = (1 + ro) * (1 + rd) * (1 - cost) ** sides - 1
    return pd.Series(r, idx), pd.Series(sides, idx), any_on


def monthly(r): return (1 + r).groupby(r.index.to_period("M")).prod() - 1


def stats(r, cash, sides=None, boot=False):
    m, mc = monthly(r), monthly(cash); x = m - mc; yrs = len(m) / 12
    eq = (1 + r).cumprod(); cal = (1 + r).groupby(r.index.year).prod() - 1
    full = r.groupby(r.index.year).size() > 220
    s = dict(cagr=(eq.iloc[-1] ** (1 / yrs) - 1) * 100, vol=m.std() * 12**.5 * 100, sharpe=x.mean() / x.std() * 12**.5 if x.std() > 1e-9 else np.nan,
             excess=x.mean() * 1200, dd=(eq / eq.cummax().clip(lower=1) - 1).min() * 100, worst_yr=cal[full].min() * 100,
             sides_yr=0 if sides is None else sides.sum() / yrs)
    if boot:
        rng = np.random.default_rng(0); n = len(x); b = 6
        st = rng.integers(0, n, (5000, -(-n // b)))
        ix = ((st[..., None] + np.arange(b)) % n).reshape(5000, -1)[:, :n]
        z = x.values[ix]; s["ex_lo"], s["ex_hi"] = np.percentile(z.mean(1) * 1200, [2.5, 97.5])
        s["sh_lo"], s["sh_hi"] = np.percentile(z.mean(1) / z.std(1) * 12**.5, [2.5, 97.5])
    return s


def table(rows): print(pd.DataFrame(rows).T.round(2).to_string(), "\n")


def main(mode):
    end = DEV_END if mode == "dev" else END
    spy, tlt, rf = load(end)
    seg = {"SPY": segments(spy), "TLT": segments(tlt)}
    H = holdings(spy, tlt); zero = np.zeros(len(spy), bool); one = ~zero
    run = {k: simulate(h, seg, rf, credit=k != NAMES[0]) for k, h in H.items()}
    cash = simulate({}, seg, rf)[0]; bh = simulate({"SPY": (one, one)}, seg, rf)[0]
    start = {k: ("2002-09-01" if "TLT" in k or "relay" in k else "1994-01-01") for k in NAMES}

    def window(a, b, common=False):
        rows = {}
        for k in NAMES:
            s = max(a, COMMON if common else start[k]); r, sd, inv = run[k]
            rows[k] = stats(r[s:b], cash[s:b], sd[s:b], True); rows[k]["inv%"] = pd.Series(inv, r.index)[s:b].mean() * 100
            rows[k]["gross_ex"] = stats(simulate(H[k], seg, rf, 0, k != NAMES[0])[0][s:b], cash[s:b])["excess"]
            rows[k]["breakeven%/side"] = rows[k]["gross_ex"] / rows[k]["sides_yr"]
            w = rows[k]["inv%"] / 100
            mix = w * bh[s:b] + (1 - w) * cash[s:b]; rows[k]["mix_cagr"] = stats(mix, cash[s:b])["cagr"]
            x, y = monthly(r[s:b]) - monthly(cash[s:b]), monthly(bh[s:b]) - monthly(cash[s:b])
            beta = np.cov(x, y)[0, 1] / y.var(); res = x - beta * y; rows[k]["beta"] = beta
            rows[k]["alpha"] = res.mean() * 1200; rows[k]["alpha_t"] = res.mean() / res.std() * len(res)**.5
        s = max(a, COMMON) if common else max(a, "1994-01-01")
        t0 = max(s, COMMON); th = simulate({"TLT": (one, one)}, seg, rf)[0]   # reference only, not a variant
        rows["TLT held"] = stats(th[t0:b], cash[t0:b], boot=True)
        rows["SPY held"] = stats(bh[s:b], cash[s:b], boot=True); rows["T-bills"] = stats(cash[s:b], cash[s:b])
        return rows

    print("DEVELOP, shared window 2002-09..2020-12 (the choice is made here)"); common = window(COMMON, DEV_END, True); table(common)
    if mode == "dev":
        pick = max(NAMES, key=lambda k: common[k]["sharpe"])
        (HERE / "choice.json").write_text(json.dumps({"chosen": pick, "dev_sharpe": {k: round(common[k]["sharpe"], 3) for k in NAMES}}, indent=1))
        print("CHOSEN:", pick)
    print("DEVELOP, each one's full history (1994 or 2002-09 to 2020-12)"); table(window("1994-01-01", DEV_END))
    if mode == "all":
        print("Chosen on development data:", json.loads((HERE / "choice.json").read_text())["chosen"])
        L = window("2021-01-01", END); print("LATER 2021-01..2026-11"); table(L)
        print("$1,000: average earned a year, and after rough tax (25%, SPY 15%)")
        for k, v in L.items(): print(f"  {k:18s} {v['cagr']*10:7.0f} {v['cagr']*10*(1 if v['cagr']<0 else .85 if k=='SPY held' else .75):7.0f}")
        blocks = [("1994", "1995"), ("1996", "2000"), ("2001", "2005"), ("2006", "2010"), ("2011", "2015"), ("2016", "2020"), ("2021", "2026")]
        for what in ("excess", "sharpe"):
            out = {}
            for a, b in blocks:
                col = {}
                for k in NAMES + ["SPY held"]:
                    r = bh if k == "SPY held" else run[k][0]
                    s = max(f"{a}-01-01", start.get(k, "1994-01-01"))
                    col[k] = stats(r[s:b], cash[s:b])[what] if s <= f"{b}-01-01" else np.nan
                    if k == NAMES[0]: col["V1 before cost"] = stats(simulate(H[k], seg, rf, 0, False)[0][s:b], cash[s:b])[what]
                out[f"{a}-{b}"] = col
            print(f"By block, after costs: {what} above cash" + (" (% a year)" if what == "excess" else "")); print(pd.DataFrame(out).round(2).to_string(), "\n")

        print("LATER, return above cash a year (95% range) at three costs per side")
        for c in (0, .0001, COST):
            for k in NAMES:
                v = stats(simulate(H[k], seg, rf, c, k != NAMES[0])[0]["2021":], cash["2021":], boot=True)
                print(f"  {c*100:.2f}% {k:18s} {v['excess']:6.2f} ({v['ex_lo']:.2f} to {v['ex_hi']:.2f}) sharpe {v['sharpe']:.2f}")
        for k, (a, (on, dy)) in [(k, next(iter(H[k].items()))) for k in NAMES[1:4]]:   # one row per round trip
            o, d = seg[a]; g, T = None, []
            for i, day in enumerate(spy.index):
                if on[i]: g = (g or 1.0) * (1 + o.iloc[i])
                if g and not dy[i]: T.append((day, g * (1 - COST)**2 - 1)); g = None
                if dy[i]:
                    g = (g or 1.0) * (1 + d.iloc[i])
                    if i + 1 < len(on) and not on[i+1]: T.append((day, g * (1 - COST)**2 - 1)); g = None
            x = pd.Series(dict(T))
            for p, q in ((start[k][:7], "2020-12"), ("2021-01", END[:7])):
                z = x[p:q] * 100; print(f"  {k} {p}..{q}: {len(z)} trades, won {(z>0).mean():.0%}, mean {z.mean():.2f}%, worst {z.min():.1f}% ({z.idxmin().date()})")

    print("OPEN PRICE CHECK"); same = (spy.O - spy.C.shift()).abs() < 0.005
    print(" Yahoo SPY open identical to the prior close, % of days:", {a: round(float(same[a:b].mean()) * 100, 1) for a, b in [("1994", "1999"), ("2000", "2005"), ("2006", "2010"), ("2011", "2015"), ("2016", end[:4])]})
    bad = (spy.O > spy.H + .011) | (spy.O < spy.L - .011); print(" opens outside the day's range:", int(bad.sum()))
    al = cached("SPY_alpaca", lambda: alpaca("SPY"))[:end]
    j = spy.join(al, rsuffix="_a", how="inner"); do = (j.O / j.O_a - 1) * 1e4; dc = (j.C / j.C_a - 1) * 1e4
    print(f" Yahoo vs Alpaca SIP, {len(j)} of {len(spy['2016':])} days: open mean {do.mean():.2f} bp, abs mean {do.abs().mean():.2f}, max {do.abs().max():.0f}, days >5bp {(do.abs()>5).sum()}; close abs mean {dc.abs().mean():.2f}, max {dc.abs().max():.0f}")
    at = cached("TLT_alpaca", lambda: alpaca("TLT"))[:end]; jt = tlt.join(at, rsuffix="_a", how="inner"); dt = (jt.C / jt.C_a - 1) * 1e4
    print(f" TLT close, {len(jt)} days: abs mean {dt.abs().mean():.2f} bp, max {dt.abs().max():.0f}")
    big = dc[dc.abs() > 50]; print(" SPY close gaps >50bp:", {str(d.date()): round(v) for d, v in big.items()})
    for a, b in [("2016-01-01", DEV_END)] + ([("2021-01-01", END)] if mode == "all" else []):
        sip = tlt.copy(); sip["C"] = at.C.reindex(sip.index).fillna(sip.C); sip["O"] = at.O.reindex(sip.index).fillna(sip.O)
        q = lambda sg: stats(simulate(H[NAMES[3]], sg, rf)[0][a:b], cash[a:b])["excess"]
        print(f" {NAMES[3]} {a[:4]}-{b[:4]} yearly return above cash: Yahoo {q(seg):.2f} / SIP {q({'TLT': segments(sip)}):.2f}")
    seg2 = {"SPY": segments(spy, al.O), "TLT": seg["TLT"]}
    for k in (NAMES[0], NAMES[2]):
        for a, b in [("2016-01-01", DEV_END)] + ([("2021-01-01", END)] if mode == "all" else []):
            q = lambda sg, c: stats(simulate(H[k], sg, rf, c, k != NAMES[0])[0][a:b], cash[a:b])["excess"]
            print(f" {k} {a[:4]}-{b[:4]} yearly return above cash: Yahoo {q(seg,COST):.2f} / SIP {q(seg2,COST):.2f}; before cost Yahoo {q(seg,0):.2f} / SIP {q(seg2,0):.2f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")

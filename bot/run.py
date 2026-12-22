"""Scheduled runner for the spike bot. Paper money only. Rebuilt 2026-12-22.

    python bot/run.py train | open | delayed | close | status     (--dry-run: open, delayed, close)

`open` predicts once before the bell and saves its picks; `delayed` trades that same file at
10:00, so the two paper accounts differ only in timing. Picks, predictions and models live in
$SPIKE_DATA. Times are New York time, and the trading calendar is Alpaca's, not ours.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402

BROKER = "https://paper-api.alpaca.markets"  # Never a setting: nothing can point this at real money.
ET = ZoneInfo("America/New_York")
ACCOUNTS = ("open", "delayed")
SIZE = 0.10                 # of the account's equity, per position
MAX_MISSING = 0.25
MAX_GAP = 0.40              # beyond this it is more likely a split than a move
CLOSE_WINDOW = timedelta(minutes=10)
DRY = False                 # set by main(); checked in api() and notify(), the only ways out


class Fail(Exception):
    """A refusal or broken input. main() reports it and exits 1."""


# ---------- plumbing ----------

def now() -> datetime:
    return datetime.now(ET)


def data() -> Path:
    d = Path(os.environ.get("SPIKE_DATA") or "~/spike-data").expanduser()
    d.mkdir(parents=True, exist_ok=True)
    return d


def scrub(text) -> str:
    text = str(text)
    for k, v in os.environ.items():
        if v and any(w in k for w in ("TOKEN", "SECRET", "API_KEY")):
            text = text.replace(v, "***")
    return text


def say(text):
    print(scrub(text), flush=True)


def api(method: str, path: str, label: str, body=None, **params):
    """The only road to the broker. Retrying a POST is safe because every order carries a fixed
    client_order_id: if the first try did get through, the second is refused as a duplicate."""
    if method != "GET" and DRY:
        say(f"WOULD SEND [{label}] {method} {BROKER}{path} {json.dumps(body) if body else ''}")
        return None
    for attempt in range(4):
        if attempt:
            time.sleep(2 ** attempt)
        try:
            r = requests.request(method, BROKER + path, headers=P.headers(label), json=body,
                                 params=params, timeout=20, allow_redirects=False)
        except requests.RequestException as e:
            err = f"{method} {path}: {type(e).__name__}"
            continue
        if r.status_code < 300:
            return r.json() if r.content else None
        err = f"{method} {path}: {r.status_code} {r.text[:200]}"
        if r.status_code not in (429, 500, 502, 503, 504):
            break
    raise Fail(err)


def notify(text: str):
    """One message to the owner. Never raises, so a Telegram outage cannot stop a trade."""
    if DRY:
        return say(f"WOULD SEND Telegram:\n{text}")
    say(text)
    try:
        r = requests.post(f"https://api.telegram.org/bot{os.environ['TELEGRAM_BOT_TOKEN']}/sendMessage",
                          json=dict(chat_id=os.environ["TELEGRAM_CHAT_ID"], text=scrub(text)[:4000]), timeout=20)
        if r.status_code != 200:
            say(f"(Telegram refused the message: {r.status_code})")
    except Exception as e:  # requests puts the URL, and so the token, in its errors: name the type only.
        say(f"(Telegram failed: {type(e).__name__})")


def calendar():
    """(previous session's date, today's open, today's close); the last two are None on a day off."""
    today = now().date()
    days = api("GET", "/v2/calendar", "open", start=str(today - timedelta(days=12)), end=str(today))
    prev = max(d["date"] for d in days if d["date"] < str(today))
    for d in days:
        if d["date"] == str(today):
            return (prev, *(datetime.fromisoformat(f"{d['date']}T{d[k]}").replace(tzinfo=ET) for k in ("open", "close")))
    return prev, None, None


# ---------- model and picks ----------

def models() -> list[Path]:
    return sorted((data() / "models").glob("model-*"))


def load_model():
    if not models():
        raise Fail("there is no trained model yet; run `train` first")
    folder = models()[-1]
    return P.Model.load(folder), json.loads((folder / "meta.json").read_text())


def load_inputs(today, **kw):
    with ThreadPoolExecutor() as ex:
        bars, vix = ex.submit(P.load_bars, today, **kw), ex.submit(P.load_vix, today)
        return bars.result(), vix.result()


def train() -> int:
    t0, today = time.time(), str(now().date())
    prev, _, _ = calendar()
    bars, vix = load_inputs(today)
    X, y = P.usable(P.features(bars, vix), P.labels(bars))
    # Judged on usable rows, so a dead SPY or sector feed counts as stale too, not only a dead stock.
    days = X.index.get_level_values(0)
    last = str(days.max().date()) if len(X) else "never"
    stocks = X[days >= days.unique().sort_values()[-5:][0]].index.get_level_values(1).nunique() if len(X) else 0
    if last == "never" or last < prev or stocks < 50:
        raise Fail(f"kept the old model: {stocks} stocks have recent data (need 50), newest complete day {last} (need {prev})")
    root = data() / "models"
    tmp = root / "tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    P.Model().fit(X, y).save(tmp)
    meta = dict(trained_at=now().isoformat(timespec="seconds"), last_bar=last, rows=len(X), stocks=stocks)
    (tmp / "meta.json").write_text(json.dumps(meta))
    # The newest folder IS the model, so one rename is the whole swap and a crash leaves the old one
    # in charge. The one before stays; to go back to it, delete the newest.
    tmp.rename(root / f"model-{now().astimezone(ZoneInfo('UTC')):%Y%m%dT%H%M%S%f}")
    for old in models()[:-2]:
        shutil.rmtree(old)
    say(f"trained in {time.time() - t0:.0f}s: {json.dumps(meta)}")
    return 0


def predict(today: str, prev: str) -> dict:
    """Today's record. `blocked` says why the inputs were not good enough to trade on."""
    model, meta = load_model()
    # 400 days is enough: the slowest feature needs 80 sessions and the averages forget by then.
    bars, vix = load_inputs(today, start=str(now().date() - timedelta(days=400)))
    px = P.premarket_prices(today)
    notes, rec = [], dict(session=today, model=meta, blocked=None, vix=None, picks=[], predictions=[])

    def done(blocked=None):
        return rec | dict(blocked=blocked, notes=notes, built_at=now().isoformat(timespec="seconds"))

    last = str(bars["C"].index[-1].date()) if len(bars["C"]) else "never"
    if last != prev:
        return done(f"daily prices end on {last}, expected {prev}")
    lag = (datetime.fromisoformat(prev) - vix.index[-1]).days
    if lag > 5:
        return done(f"VIX data ends on {vix.index[-1].date()}")
    if lag > 0:
        notes.append(f"VIX is from {vix.index[-1].date()}, not {prev}")
    age = (now() - datetime.fromisoformat(meta["trained_at"])).days
    if age > 14:
        notes.append(f"the model is {age} days old")
    # Yesterday's prices are not restated for a split that happens today, which looks like a crash.
    gap = (px / bars["C"].iloc[-1].reindex(px.index) - 1).abs()
    if len(odd := list(gap.index[gap > MAX_GAP])):
        notes.append(f"ignored, over {MAX_GAP:.0%} from yesterday (a split?): {' '.join(odd)}")
        px = px.drop(odd)
    if gone := [s for s in ("SPY", *P.SECTORS) if s not in px.index]:
        return done(f"no premarket price for {' '.join(gone)}")
    X = P.features(P.add_today(bars, today, px), vix).loc[P.pd.Timestamp(today)].dropna()
    out = [s for s in P.STOCKS if s not in X.index]
    if len(out) > MAX_MISSING * len(P.STOCKS):
        return done(f"{len(out)} of {len(P.STOCKS)} stocks have no usable data")
    if out:
        notes.append(f"left out, no usable data: {' '.join(out)}")
    pred, rec["vix"] = model.predict(X), float(X["vix"].iloc[0])

    def rows(d):
        return json.loads(d.assign(ref=px.reindex(d.index)).rename_axis("sym").reset_index().to_json(orient="records"))
    rec.update(predictions=rows(pred), picks=rows(P.pick(pred, rec["vix"])))
    return done()


def picks_file(today: str, dry=False) -> Path:
    # A dry run gets its own file, or the real 10:00 run would trade a rehearsal.
    return data() / "days" / f"{today}{'.dry' if dry else ''}.json"


def read_picks(today: str, opened: datetime) -> dict:
    """Today's saved record, or Fail. A file from after the bell could know how the day went."""
    f = picks_file(today)
    if DRY and not f.exists():
        f = picks_file(today, dry=True)
    if not f.exists():
        raise Fail(f"no saved picks for {today}; the open run did not finish")
    rec = json.loads(f.read_text())
    built = datetime.fromisoformat(rec.get("built_at") or "1970-01-01")
    if built.tzinfo is None:
        raise Fail("the saved picks have no usable build time")
    if rec.get("session") != today or str(built.astimezone(ET).date()) != today:
        raise Fail(f"the saved picks are from another day ({rec.get('session')}, built {built})")
    if built >= opened and not DRY:
        raise Fail(f"the saved picks were built at {built}, not before the open")
    return rec


# ---------- trading ----------

def bracket(pick: dict, ref: float, equity: float, cid: str) -> dict:
    up, down = (f"{ref * (1 + s * P.BRACKET):.2f}" for s in (1, -1))
    long = pick["side"] == "long"
    return dict(symbol=pick["sym"], qty=str(int(equity * SIZE // ref)), side="buy" if long else "sell", type="market",
                time_in_force="day", order_class="bracket", client_order_id=cid,
                take_profit=dict(limit_price=up if long else down), stop_loss=dict(stop_price=down if long else up))


def trade(label: str, rec: dict, refs: dict, until: datetime) -> int:
    """Send one bracket per pick, then one message. Every outcome gets a line, good or bad."""
    lines, sent, bad = [], 0, 0
    if rec["blocked"]:
        lines.append(f"No trades, the data was not good enough: {rec['blocked']}")
    elif not rec["picks"]:
        lines.append(f"No trades: VIX is {rec['vix']:.1f}, the limit is {P.VIX_MAX:.0f}" if not rec["vix"] < P.VIX_MAX
                     else "No trades: no expected move was bigger than the costs")
    else:
        equity = float(api("GET", "/v2/account", label)["equity"])
        held = {p["symbol"] for p in api("GET", "/v2/positions", label)}
        used = {o["client_order_id"] for o in api("GET", "/v2/orders", label, status="all", limit=500,
                                                  after=f"{rec['session']}T00:00:00Z")}
        for p in rec["picks"]:
            sym, ref = p["sym"], refs.get(p["sym"])
            cid = f"spike-{rec['session']}-{label}-{sym}"
            if cid in used:  # before `held`, so a rerun reads as a rerun
                lines.append(f"{sym}: already ordered today")
                continue
            if sym in held or not ref:
                lines.append(f"{sym}: skipped, " + ("already held" if sym in held else "no price right now"))
                continue
            o = bracket(p, ref, equity, cid)
            if o["qty"] == "0":
                lines.append(f"{sym}: skipped, one share costs more than {SIZE:.0%} of the account")
                continue
            try:
                if now() >= until and not DRY:
                    raise Fail("too late, not sent")
                api("POST", "/v2/orders", label, body=o)
                sent += 1
                lines.append(f"{p['side']} {o['qty']} {sym} at about {ref:.2f} (target {o['take_profit']['limit_price']}, "
                             f"stop {o['stop_loss']['stop_price']})")
            except Fail as e:  # one refusal, such as a stock that cannot be shorted, must not stop the rest
                if "client_order_id must be unique" in str(e):
                    lines.append(f"{sym}: already ordered today")
                    continue
                bad += 1
                lines.append(f"{sym}: FAILED, {e}")
        if left := held - {p["sym"] for p in rec["picks"]}:
            lines.append(f"Still held from before: {' '.join(sorted(left))}")
    lines += [f"Note: {n}" for n in rec["notes"]]
    notify(f"Spike bot, {label} account (paper), {rec['session']}\n" + "\n".join(lines))
    return 1 if bad and not sent else 0


def off_day(opened) -> bool:
    if opened is None:
        say(f"{now():%a %Y-%m-%d} is not a trading day; nothing to do")
    return opened is None


def open_() -> int:
    today = str(now().date())
    prev, opened, _ = calendar()
    if off_day(opened):
        return 0
    # Not hours early either: such a file would be reused by the 9:15 run.
    if not DRY and not opened - timedelta(minutes=30) <= now() < opened:
        raise Fail(f"it is {now():%H:%M}; the open run belongs in the half hour before {opened:%H:%M}. Saved and traded nothing")
    try:  # A rerun must reuse the first picks: fresh prices could choose other stocks, on top of these.
        rec = None if DRY else read_picks(today, opened)
    except (Fail, ValueError):
        rec = None
    if rec is None or rec["blocked"]:
        rec = predict(today, prev)
        if now() >= opened and not DRY:
            raise Fail(f"predictions were ready at {now():%H:%M:%S}, after the open. Saved and traded nothing")
        f = picks_file(today, DRY)
        f.parent.mkdir(exist_ok=True)
        f.with_suffix(".tmp").write_text(json.dumps(rec, indent=1))
        os.replace(f.with_suffix(".tmp"), f)
        say(f"saved {f}")
    rc = trade("open", rec, {p["sym"]: p["ref"] for p in rec["picks"]}, opened)
    return 1 if rec["blocked"] else rc


def delayed() -> int:
    today = str(now().date())
    _, opened, _ = calendar()
    if off_day(opened):
        return 0
    until = opened + timedelta(minutes=60)
    if not DRY and not opened + timedelta(minutes=15) <= now() < until:
        raise Fail(f"it is {now():%H:%M}; the delayed run belongs around 10:00. Traded nothing")
    rec = read_picks(today, opened)
    # The picks are the saved ones, but target and stop hang off the price actually paid now.
    refs = P.premarket_prices(today).to_dict() if rec["picks"] else {}
    return trade("delayed", rec, refs, until)


def flatten(label: str, until: datetime) -> list[str]:
    """Cancel, then sell, then look again until flat. Shares promised to a bracket leg cannot be
    sold, so the cancels have to finish first. Returns what is still there at the deadline."""
    left, cancelled = ["not checked"], False
    while now() < until:
        orders = api("GET", "/v2/orders", label, status="open", limit=500)
        held = api("GET", "/v2/positions", label)
        left = [p["symbol"] for p in held] + [f"order {o['symbol']}" for o in orders]
        if DRY:
            say(f"[{label}] open now: {' '.join(left) or 'nothing'}")
        if not cancelled:
            api("DELETE", "/v2/orders", label)
            cancelled = True
        elif not left:
            return []
        elif not orders:
            api("DELETE", "/v2/positions", label)
        if DRY:
            api("DELETE", "/v2/positions", label)
            return []
        time.sleep(2)
    return left


def close() -> int:
    _, opened, closes = calendar()
    if off_day(opened):
        return 0
    if not DRY:
        if closes <= now() < closes + CLOSE_WINDOW:  # an order sent now would wait for tomorrow's open
            raise Fail(f"the market closed at {closes:%H:%M}, before this ran. Positions may be held overnight")
        if not closes - CLOSE_WINDOW <= now() < closes:
            say(f"it is {now():%H:%M} and today's close is {closes:%H:%M}; nothing to do")
            return 0

    def one(label):
        try:
            until = now() + timedelta(minutes=3)
            left = flatten(label, until if DRY else min(until, closes))
            word = ("dry run, not checked" if DRY else "flat") if not left else f"NOT FLAT: {', '.join(left)}"
            return not left, f"{label}: {word}, {money(label)}"
        except Exception as e:  # the other account still has to be closed
            return False, f"{label}: FAILED, {type(e).__name__} {e}"
    with ThreadPoolExecutor() as ex:
        res = list(ex.map(one, ACCOUNTS))
    notify(f"Spike bot, close (paper), {now():%Y-%m-%d}\n" + "\n".join(line for _, line in res))
    return 0 if all(ok for ok, _ in res) else 1


def money(label) -> str:
    a = api("GET", "/v2/account", label)
    e, was = float(a["equity"]), float(a.get("last_equity") or 0)
    return f"${e:,.2f}" + (f" ({e / was - 1:+.2%} since the last close)" if was else "")


def status() -> int:
    for label in ACCOUNTS:
        say(f"{label}: {money(label)}, {len(api('GET', '/v2/orders', label, status='open', limit=500))} open orders")
        for p in api("GET", "/v2/positions", label):
            say(f"  {p['side']} {p['qty']} {p['symbol']} at {p['avg_entry_price']}, now {p['current_price']} ({p['unrealized_pl']})")
    return 0


COMMANDS = dict(train=train, open=open_, delayed=delayed, close=close, status=status)


def main(argv=None) -> int:
    global DRY
    ap = argparse.ArgumentParser(description="Spike bot runner, paper accounts only")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in COMMANDS:
        s = sub.add_parser(c)
        if c in ("open", "delayed", "close"):
            s.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    DRY = getattr(a, "dry_run", False)
    if DRY:
        say(f"=== DRY RUN at {now():%Y-%m-%d %H:%M} New York. Nothing is sent. Clock guards are off, so away from the\n"
            f"=== real slot the prices are just the latest trades and these are NOT the picks the bot would make. ===")
    try:
        return COMMANDS[a.cmd]()
    except Exception as e:
        say(traceback.format_exc())
        notify(f"Spike bot, {a.cmd} FAILED (paper), {now():%Y-%m-%d %H:%M}\n{e if isinstance(e, Fail) else f'{type(e).__name__}: {e}'}")
        return 1


def _stopped(*_):
    raise RuntimeError("systemd stopped the run, most likely for taking too long")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stopped)  # so a timeout is reported instead of dying silently
    sys.exit(main())

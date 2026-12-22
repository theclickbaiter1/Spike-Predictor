"""Offline checks for bot/run.py. Run: python tests/test_bot_run.py

HTTP is faked at Session.request, which every requests call goes through, so nothing here can
reach a real account even when the real keys are in the environment.
"""
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import threading
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "bot"), str(ROOT / "tests")]
TOKEN = "123456:SECRET-telegram-token"
os.environ.update({"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": "42", "ALPACA_API_KEY": "key-open",
                   "ALPACA_SECRET_KEY": "sec-open", "ALPACA_API_KEY_DELAYED": "key-delayed", "ALPACA_SECRET_KEY_DELAYED": "sec-delayed"})

import pandas as pd  # noqa: E402
import requests  # noqa: E402

import pipeline as P  # noqa: E402
import run as R  # noqa: E402
from test_bot import fake  # noqa: E402

DAY, PREV = "2026-12-23", "2026-12-22"          # a Wednesday; the 24th is a real half day, the 25th is off
HOURS = {PREV: "16:00", DAY: "16:00", "2026-12-24": "13:00"}
PICKS = {"NVDA": .03, "AAPL": -.02, "JPM": .01}  # expected move per stock; the sign is the side


class Resp:
    def __init__(self, code, body):
        self.status_code, self.body, self.text = code, body, json.dumps(body)
        self.content = self.text.encode()

    def json(self):
        return self.body


class World:
    """A pretend broker with two accounts, plus Telegram, a clock and the market data."""

    def __init__(self, clock, day=DAY):
        self.day, self.log, self.messages, self.reject, self.telegram = day, [], [], set(), "ok"
        self.orders = {"open": {}, "delayed": {}}      # client_order_id -> order
        self.positions = {"open": [], "delayed": []}
        self.stuck = False
        self.set(clock)
        self.bars, self.vix = fake()
        ix = pd.bdate_range(end=PREV, periods=len(self.vix))
        self.vix = pd.Series(15.0, ix)
        self.bars = {k: v.set_axis(ix) for k, v in self.bars.items()}
        self.px = self.bars["C"].iloc[-1] * 1.01
        R.data = lambda: self.dir
        self.dir = Path(tempfile.mkdtemp(dir=TMP.name))
        R.now, R.time.sleep = (lambda: self.clock + getattr(self.slept, 'by', R.timedelta())), self.sleep
        R.load_model = lambda: (self, dict(trained_at=f"{PREV}T08:00:00-05:00"))
        P.load_bars, P.load_vix, P.premarket_prices = (lambda *a, **k: self.bars), (lambda *a: self.vix), (lambda *a: self.px)
        requests.sessions.Session.request = lambda _s, method, url, **kw: self.http(method, url, **kw)

    def set(self, clock):
        self.clock = datetime.fromisoformat(f"{self.day}T{clock}").replace(tzinfo=R.ET)
        self.slept = threading.local()  # `close` runs both accounts at once; one waiting must not age the other

    def sleep(self, s):
        self.slept.by = getattr(self.slept, 'by', R.timedelta()) + R.timedelta(seconds=s)

    def predict(self, X):  # stands in for the model
        return pd.DataFrame({"p_spike": .5, "p_up": .5, "edge": [PICKS.get(s, 0.0) for s in X.index]}, index=X.index)

    def http(self, method, url, headers=None, json=None, params=None, **kw):
        self.log.append((method, url))
        if "telegram" in url:
            if self.telegram == "down":
                raise requests.ConnectionError(f"Max retries exceeded with url: {url}")
            self.messages.append(json)
            return Resp(200, {})
        assert url.startswith("https://paper-api.alpaca.markets/v2/") and kw["allow_redirects"] is False, url
        acct, path = headers["APCA-API-KEY-ID"].split("-")[1], url.split("/v2/")[1]
        orders, pos = self.orders[acct], self.positions[acct]
        if path == "calendar":
            return Resp(200, [dict(date=d, open="09:30", close=c) for d, c in HOURS.items() if params["start"] <= d <= params["end"]])
        if path == "account":
            return Resp(200, dict(equity="100000", last_equity="99000"))
        if path == "positions" and method == "DELETE":
            assert not [o for o in orders.values() if o["live"]], "sold while a bracket still held the shares"
            if not self.stuck:
                pos.clear()
            return Resp(207, [])
        if path == "positions":
            return Resp(200, [dict(symbol=s) for s in pos])
        if method == "DELETE":
            for o in orders.values():
                o["live"] = False
            return Resp(207, [])
        if method == "GET":
            return Resp(200, [o for o in orders.values() if o["live"] or params["status"] == "all"])
        if json["symbol"] in self.reject:
            return Resp(403, dict(message=f"asset {json['symbol']} cannot be sold short"))
        if json["client_order_id"] in orders:
            return Resp(422, dict(message="client_order_id must be unique"))
        orders[json["client_order_id"]] = json | dict(live=True)
        return Resp(200, {})

    def run(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            self.rc = R.main(list(argv))
        self.out = out.getvalue()
        for v in (TOKEN, "sec-open", "sec-delayed"):
            assert v not in self.out, "a secret was printed"
        return self

    def symbols(self, acct):
        return [o["symbol"] for o in self.orders[acct].values()]

    def writes(self):
        return [x for x in self.log if x[0] != "GET"]


REAL_LOAD_MODEL = R.load_model
TMP = tempfile.TemporaryDirectory()


def test_normal_day():
    w = World("09:15").run("open")
    assert w.rc == 0 and w.symbols("open") == ["NVDA", "AAPL", "JPM"] and not w.symbols("delayed"), w.out
    o, ref = w.orders["open"][f"spike-{DAY}-open-NVDA"], w.px["NVDA"]
    assert (o["side"], o["type"], o["time_in_force"], o["order_class"]) == ("buy", "market", "day", "bracket")
    assert int(o["qty"]) == int(10000 // ref)
    assert o["take_profit"]["limit_price"] == f"{ref * 1.04:.2f}" and o["stop_loss"]["stop_price"] == f"{ref * .96:.2f}"
    s = w.orders["open"][f"spike-{DAY}-open-AAPL"]
    assert s["side"] == "sell" and float(s["take_profit"]["limit_price"]) < w.px["AAPL"] < float(s["stop_loss"]["stop_price"])
    rec = json.loads((w.dir / "days" / f"{DAY}.json").read_text())
    assert rec["session"] == DAY and rec["built_at"].startswith(f"{DAY}T09:15") and len(rec["predictions"]) == len(P.STOCKS)
    assert len(w.messages) == 1 and w.messages[0]["chat_id"] == "42"
    # 10:00 trades the same stocks at the price of 10:00, without a new prediction
    w.set("10:00"), PICKS.update(XOM=.09)
    try:
        w.px = w.px * 1.1
        assert w.run("delayed").rc == 0 and w.symbols("delayed") == ["NVDA", "AAPL", "JPM"], w.out
        assert w.orders["delayed"][f"spike-{DAY}-delayed-NVDA"]["take_profit"]["limit_price"] == f"{w.px['NVDA'] * 1.04:.2f}"
    finally:
        del PICKS["XOM"]


def test_day_off():
    for cmd in ("open", "delayed", "close"):
        w = World("09:15", "2026-12-25").run(cmd)
        assert w.rc == 0 and not w.writes() and not list(w.dir.iterdir()) and "not a trading day" in w.out


def test_late_open_refused():
    for clock in ("09:30", "11:00", "03:00"):
        w = World(clock).run("open")
        assert w.rc == 1 and not w.symbols("open") and not list(w.dir.iterdir()) and len(w.messages) == 1
    w = World("09:29")  # started in time, but the predictions took too long
    slow = w.predict
    w.predict = lambda X: (w.set("09:30"), slow(X))[1]
    assert w.run("open").rc == 1 and not w.symbols("open") and not list(w.dir.iterdir())


def test_bad_picks_refused():
    w = World("09:15").run("open")
    f = w.dir / "days" / f"{DAY}.json"
    good = json.loads(f.read_text())
    w.set("10:00")
    for change in (dict(session=PREV), dict(built_at=f"{PREV}T09:15:00-05:00"), dict(built_at=f"{DAY}T09:30:00-05:00"),
                   dict(built_at=f"{DAY}T14:31:00+00:00"), dict(built_at=f"{DAY}T09:15:00"), dict(built_at=None)):
        f.write_text(json.dumps(good | change))
        assert w.run("delayed").rc == 1 and not w.symbols("delayed"), change
    f.unlink()
    assert w.run("delayed").rc == 1 and "no saved picks" in w.out
    f.write_text(json.dumps(good))
    for clock in ("09:20", "10:30", "20:00"):  # evening orders would fill the next morning
        w.set(clock)
        assert w.run("delayed").rc == 1 and not w.symbols("delayed")


def test_rerun_is_harmless():
    w = World("09:15").run("open")
    before = dict(w.orders["open"])
    w.positions["open"] = ["JPM"]
    PICKS.update(XOM=.09)  # a second prediction would now choose another stock
    try:
        assert w.run("open").rc == 0 and w.orders["open"] == before and w.out.count("already ordered") == 3
    finally:
        del PICKS["XOM"]
    # and if the list of orders ever came back empty, the broker still refuses the repeated id
    http = w.http
    w.http = lambda m, u, **k: Resp(200, []) if m == "GET" and u.endswith("/orders") else http(m, u, **k)
    assert w.run("open").rc == 0 and w.orders["open"] == before and "FAILED" not in w.out


def test_held_symbol_skipped():
    w = World("09:15")
    w.positions["open"] = ["NVDA", "GME"]
    w.run("open")
    assert w.symbols("open") == ["AAPL", "JPM"] and "NVDA: skipped, already held" in w.out and "Still held from before: GME" in w.out


def test_one_rejection():
    w = World("09:15")
    w.reject = {"NVDA"}
    assert w.run("open").rc == 0 and w.symbols("open") == ["AAPL", "JPM"]
    assert "NVDA: FAILED" in w.messages[0]["text"]
    w = World("09:15")
    w.reject = set(PICKS)
    assert w.run("open").rc == 1


def test_missing_data():
    for gone, ok in ((["GME"], True), (["SPY"], False), (["XLE"], False), (P.STOCKS[:len(P.STOCKS) // 4 + 1], False)):
        w = World("09:15")
        w.px = w.px.drop(gone)
        w.run("open")
        assert bool(w.symbols("open")) == ok and w.rc == (0 if ok else 1), (gone, w.out)
        assert ("GME" if ok else "not good enough") in w.messages[0]["text"]
    w.set("10:00")
    assert w.run("delayed").rc == 0 and not w.symbols("delayed") and "No trades" in w.out  # blocked is told, not guessed
    w = World("09:15")
    w.bars = {k: v.iloc[:-1] for k, v in w.bars.items()}
    assert w.run("open").rc == 1 and not w.symbols("open") and "daily prices end on 2026-12-21" in w.out
    w = World("09:15")
    w.px["NVDA"] /= 10  # a 10-for-1 split today
    w.run("open")
    assert "NVDA" not in w.symbols("open") and "a split?" in w.out


def test_close_guard():
    for day, clock, acts in ((DAY, "12:55", 0), (DAY, "15:55", 1), (DAY, "15:40", 0), ("2026-12-24", "12:55", 1), ("2026-12-24", "15:55", 0)):
        w = World(clock, day)
        w.positions = {"open": ["NVDA"], "delayed": ["AAPL"]}
        w.orders["open"]["leg"] = dict(symbol="NVDA", live=True, client_order_id="leg")
        w.run("close")
        assert w.rc == 0 and bool(w.writes()) == bool(acts), (day, clock, w.out)
        assert w.positions == ({"open": [], "delayed": []} if acts else {"open": ["NVDA"], "delayed": ["AAPL"]})
        assert len(w.messages) == acts and w.out.count("flat") == 2 * acts
    w = World("16:01")
    assert w.run("close").rc == 1 and len(w.writes()) == len(w.messages) == 1


def test_close_not_flat():
    w = World("15:55")
    w.positions["open"], w.stuck = ["NVDA"], True
    assert w.run("close").rc == 1 and "NOT FLAT: NVDA" in w.messages[0]["text"] and "delayed: flat" in w.messages[0]["text"]
    w = World("15:55")  # one broken account must not leave the other one open
    w.positions["delayed"], http = ["NVDA"], w.http
    w.http = lambda m, u, **k: Resp(401, {}) if k.get("headers", {}).get("APCA-API-KEY-ID") == "key-open" and "calendar" not in u else http(m, u, **k)
    assert w.run("close").rc == 1 and not w.positions["delayed"] and "open: FAILED" in w.out


def test_paper_only():
    code = "".join(f.read_text(encoding="utf-8") for f in (ROOT / "bot").rglob("*") if f.is_file() and f.suffix in (".py", ".sh", ".service", ".timer"))
    hosts = set(re.findall(r"[\w.-]*alpaca\.markets", code))
    assert hosts <= {"paper-api.alpaca.markets", "data.alpaca.markets"}, hosts
    assert R.BROKER == "https://paper-api.alpaca.markets" and not re.search(r"BROKER\s*=(?!=).*environ|--live", code)
    os.environ["APCA_API_BASE_URL"] = "https://api.alpaca" + ".markets"
    try:
        assert World("09:15").run("open").rc == 0  # World.http refuses any other address
    finally:
        del os.environ["APCA_API_BASE_URL"]


def test_token_and_telegram():
    w = World("09:15")
    w.telegram = "down"
    assert w.run("open").rc == 0 and len(w.symbols("open")) == 3 and "Telegram failed: ConnectionError" in w.out
    w = World("09:15")

    def boom(*a):
        raise RuntimeError(f"cannot reach https://api.telegram.org/bot{TOKEN}/x with sec-open")
    P.load_vix = boom
    assert w.run("open").rc == 1 and "RuntimeError" in w.out and TOKEN not in w.messages[0]["text"] and "***" in w.messages[0]["text"]


def test_dry_run():
    for clock in ("09:15", "20:00"):
        w = World(clock)
        w.positions["delayed"] = ["GME"]
        for cmd in ("open", "delayed", "close"):
            assert w.run(cmd, "--dry-run").rc == 0 and "DRY RUN" in w.out and "WOULD SEND" in w.out, w.out
        assert not w.writes() and w.positions["delayed"] == ["GME"]
        assert not (w.dir / "days" / f"{DAY}.json").exists()  # or 10:00 would trade the rehearsal


def test_train():
    w = World("08:00")
    R.load_model = REAL_LOAD_MODEL
    P.PARAMS["n_estimators"], keep = 5, P.PARAMS["n_estimators"]
    try:
        assert w.run("open").rc == 1  # 08:00
        w.set("09:15")
        assert w.run("open").rc == 1 and "no trained model" in w.out
        for _ in range(3):
            assert w.run("train").rc == 0, w.out
            w.sleep(1)
        kept = R.models()
        meta = json.loads((kept[-1] / "meta.json").read_text())
        assert len(kept) == 2 and meta["last_bar"] == PREV and meta["rows"] > 1000
        assert w.run("open").rc == 0, w.out  # the saved model loads and scores today's row
        good = w.bars
        for bad in ({k: v.iloc[:-1] for k, v in good.items()},
                    {k: v.assign(**{s: float("nan") for s in P.STOCKS[:len(P.STOCKS) - 49]}) for k, v in good.items()},
                    {k: v.assign(SPY=float("nan")) for k, v in good.items()}):
            w.bars = bad
            assert w.run("train").rc == 1 and R.models() == kept and "kept the old model" in w.out, w.out
    finally:
        P.PARAMS["n_estimators"] = keep


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)

#!/usr/bin/env python3
"""Auto stock manager: watches ANY ticker and automatically buys/sells.

Works with any symbol Yahoo Finance knows: US stocks (AAPL), ETFs (SPY),
foreign listings (SHOP.TO, VOD.L, 7203.T), crypto (BTC-USD), indices, etc.

Strategy (per symbol):
  BUY  when fast SMA crosses above slow SMA (and not already holding it)
  SELL when fast SMA crosses below slow SMA, OR stop-loss / take-profit hit
  Circuit breaker: sell everything and halt if equity drops --max-drawdown

Modes:
  backtest  replay real historical prices to see how the strategy would have done
  paper     live real prices, fake money; portfolio saved to portfolio.json
  alpaca    live real prices, orders sent to an Alpaca account
            (paper account by default; --live for real money)
  sim       random fake prices, works offline

Examples:
  python3 stock_manager.py backtest NVDA AMD INTC --range 2y
  python3 stock_manager.py paper AAPL TSLA BTC-USD --interval 60
  python3 stock_manager.py paper --status
  ALPACA_KEY=.. ALPACA_SECRET=.. python3 stock_manager.py alpaca AAPL MSFT
"""
import argparse, csv, json, os, random, sys, time, urllib.parse, urllib.request
from collections import deque
from datetime import datetime

# ------------------------------------------------------------- market data
def yahoo_bars(symbol, range_="2y", interval="1d"):
    """Return [(unix_ts, close), ...] for any Yahoo Finance symbol."""
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}"
           f"?range={range_}&interval={interval}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Could not fetch {symbol}: HTTP {e.code} (is the ticker right?)")
    res = (data.get("chart") or {}).get("result")
    if not res:
        raise SystemExit(f"No data for {symbol}: {data.get('chart', {}).get('error')}")
    res = res[0]
    closes = res["indicators"]["quote"][0]["close"]
    return [(t, c) for t, c in zip(res.get("timestamp", []), closes) if c is not None]


# ---------------------------------------------------------------- strategy
class Strategy:
    def __init__(self, fast, slow, stop, take):
        self.fast, self.slow, self.stop, self.take = fast, slow, stop, take
        self.hist, self.prev = {}, {}

    def signal(self, sym, px, entry_px):
        """Feed one price; return ('buy'|'sell'|None, reason)."""
        h = self.hist.setdefault(sym, deque(maxlen=self.slow))
        h.append(px)
        if len(h) < self.slow:
            return None, "warming up"
        diff = sum(list(h)[-self.fast:]) / self.fast - sum(h) / self.slow
        prev, self.prev[sym] = self.prev.get(sym), diff
        if entry_px is not None:
            if px <= entry_px * (1 - self.stop): return "sell", "stop-loss"
            if px >= entry_px * (1 + self.take): return "sell", "take-profit"
            if prev is not None and prev > 0 >= diff: return "sell", "SMA cross down"
        elif prev is not None and prev <= 0 < diff:
            return "buy", "SMA cross up"
        return None, ""


# ----------------------------------------------------------------- brokers
class PaperBroker:
    """Fake-money broker. Optionally persists to a JSON file."""
    def __init__(self, cash, path=None):
        self.path = path
        self.s = {"cash": cash, "positions": {}, "start_equity": None, "halted": False}
        if path and os.path.exists(path):
            with open(path) as f: self.s = json.load(f)
    def save(self):
        if self.path:
            with open(self.path, "w") as f: json.dump(self.s, f, indent=2)
    def entry(self, sym):
        p = self.s["positions"].get(sym); return p["entry"] if p else None
    def qty(self, sym):
        p = self.s["positions"].get(sym); return p["qty"] if p else 0
    def buying_power(self): return self.s["cash"]
    def buy(self, sym, qty, px):
        self.s["cash"] -= qty * px; self.s["positions"][sym] = {"qty": qty, "entry": px}; self.save()
    def sell(self, sym, qty, px):
        self.s["cash"] += qty * px; self.s["positions"].pop(sym, None); self.save()
    def equity(self, prices):
        return self.s["cash"] + sum(p["qty"] * prices.get(s, p["entry"])
                                    for s, p in self.s["positions"].items())


class AlpacaBroker:
    def __init__(self, live):
        try:
            self.key, self.sec = os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"]
        except KeyError:
            raise SystemExit("Set ALPACA_KEY and ALPACA_SECRET environment variables.")
        self.base = "https://api.alpaca.markets" if live else "https://paper-api.alpaca.markets"
        self.s = {"start_equity": None, "halted": False}
    def _req(self, method, path, body=None):
        req = urllib.request.Request(self.base + path, method=method,
            data=json.dumps(body).encode() if body else None,
            headers={"APCA-API-KEY-ID": self.key, "APCA-API-SECRET-KEY": self.sec,
                     "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15) as r: return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            raise
    def _pos(self, sym): return self._req("GET", f"/v2/positions/{sym.replace('-', '')}")
    def entry(self, sym):
        p = self._pos(sym); return float(p["avg_entry_price"]) if p else None
    def qty(self, sym):
        p = self._pos(sym); return float(p["qty"]) if p else 0
    def buying_power(self): return float(self._req("GET", "/v2/account")["buying_power"])
    def equity(self, prices): return float(self._req("GET", "/v2/account")["equity"])
    def _order(self, sym, qty, side):
        self._req("POST", "/v2/orders", {"symbol": sym.replace("-", "/"), "qty": str(qty), "side": side,
                  "type": "market", "time_in_force": "gtc" if "-" in sym else "day"})
    def buy(self, sym, qty, px): self._order(sym, qty, "buy")
    def sell(self, sym, qty, px): self._order(sym, qty, "sell")
    def save(self): pass


# ----------------------------------------------------------------- manager
class Manager:
    def __init__(self, broker, strat, alloc, max_dd, fractional, trade_log=None, quiet=False):
        self.b, self.strat, self.alloc, self.max_dd = broker, strat, alloc, max_dd
        self.fractional, self.trade_log, self.quiet = fractional, trade_log, quiet
        self.trades = []

    def log(self, when, msg):
        if not self.quiet: print(f"[{when}] {msg}", flush=True)

    def record(self, when, side, sym, qty, px, why, pnl=None):
        self.trades.append((when, side, sym, qty, px, why, pnl))
        if self.trade_log:
            new = not os.path.exists(self.trade_log)
            with open(self.trade_log, "a", newline="") as f:
                w = csv.writer(f)
                if new: w.writerow(["time", "side", "symbol", "qty", "price", "reason", "pnl"])
                w.writerow([when, side, sym, qty, round(px, 4), why, "" if pnl is None else round(pnl, 2)])

    def step(self, when, prices):
        s = self.b.s
        eq = self.b.equity(prices)
        if s["start_equity"] is None: s["start_equity"] = eq; self.b.save()
        if s["halted"]: return eq
        if eq < s["start_equity"] * (1 - self.max_dd):
            s["halted"] = True
            self.log(when, f"MAX DRAWDOWN: equity {eq:,.2f}; selling everything and halting")
            for sym in prices:
                if self.b.qty(sym): self.close(when, sym, prices[sym], "drawdown")
            self.b.save()
            return eq
        for sym, px in prices.items():
            entry = self.b.entry(sym)
            action, why = self.strat.signal(sym, px, entry)
            if action == "sell" and entry is not None:
                self.close(when, sym, px, why)
            elif action == "buy":
                budget = min(eq * self.alloc, self.b.buying_power())
                frac = self.fractional or sym.endswith(("-USD", "-EUR", "-GBP", "=X"))
                qty = round(budget / px, 6) if frac else int(budget // px)
                if qty > 0:
                    self.b.buy(sym, qty, px)
                    self.log(when, f"BUY  {qty:>10g} {sym:<8} @ {px:,.2f}  ({why})")
                    self.record(when, "BUY", sym, qty, px, why)
        return eq

    def close(self, when, sym, px, why):
        qty, entry = self.b.qty(sym), self.b.entry(sym)
        self.b.sell(sym, qty, px)
        pnl = (px - entry) * qty
        self.log(when, f"SELL {qty:>10g} {sym:<8} @ {px:,.2f}  ({why}, P&L {pnl:+,.2f})")
        self.record(when, "SELL", sym, qty, px, why, pnl)


# -------------------------------------------------------------------- modes
def stamp(ts): return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")

def run_backtest(o, strat):
    data = {s: dict(yahoo_bars(s, o.range, o.bar)) for s in o.symbols}
    timeline = sorted(set().union(*data.values()))
    b = PaperBroker(o.cash)
    m = Manager(b, strat, o.alloc, o.max_drawdown, o.fractional, quiet=o.quiet)
    last, eq = {}, o.cash
    for t in timeline:
        for s in o.symbols:
            if t in data[s]: last[s] = data[s][t]
        eq = m.step(stamp(t)[:10] if o.bar.endswith("d") else stamp(t),
                    {s: data[s][t] for s in o.symbols if t in data[s]})
    eq = b.equity(last)
    sells = [t for t in m.trades if t[1] == "SELL"]
    wins = sum(1 for t in sells if t[6] > 0)
    print(f"\n=== Backtest {', '.join(o.symbols)} | {o.range} of {o.bar} bars ===")
    print(f"Strategy:     {o.cash:,.2f} -> {eq:,.2f}  ({(eq/o.cash-1)*100:+.2f}%)")
    print(f"Trades:       {len(m.trades)}  (closed {len(sells)}, win rate "
          f"{(wins/len(sells)*100 if sells else 0):.0f}%)")
    first = {s: data[s][min(data[s])] for s in o.symbols}
    bh = sum(last[s] / first[s] for s in o.symbols) / len(o.symbols)
    print(f"Buy & hold:   {o.cash:,.2f} -> {o.cash*bh:,.2f}  ({(bh-1)*100:+.2f}%)  (equal-weight)")
    if b.s["positions"]:
        print("Still holding:", ", ".join(f"{s} x{p['qty']:g}" for s, p in b.s["positions"].items()))


def run_live(o, strat, broker):
    m = Manager(broker, strat, o.alloc, o.max_drawdown, o.fractional, trade_log=o.trade_log)
    # warm up the moving averages with recent bars so trading can start right away
    seen = {}
    for s in o.symbols:
        bars = yahoo_bars(s, o.warmup_range, o.bar)
        for t, px in bars[:-1]:
            strat.signal(s, px, broker.entry(s))
        seen[s] = bars[-2][0] if len(bars) > 1 else None
        strat.prev.pop(s, None)  # don't act on a crossover that already happened
    print(f"Watching {', '.join(o.symbols)} every {o.interval:g}s on {o.bar} bars. Ctrl+C to stop.")
    while True:
        prices, now = {}, None
        for s in o.symbols:
            try:
                bars = yahoo_bars(s, "1d" if o.bar.endswith("m") else "5d", o.bar)
            except SystemExit as e:
                print(e); continue
            if bars and bars[-1][0] != seen.get(s):   # only act on a NEW bar
                seen[s] = bars[-1][0]; prices[s] = bars[-1][1]; now = stamp(bars[-1][0])
        if prices:
            eq = m.step(now, prices)
            print(f"[{datetime.now():%H:%M:%S}] equity {eq:,.2f}  "
                  + "  ".join(f"{s} {p:,.2f}" for s, p in prices.items()), flush=True)
        if broker.s.get("halted"):
            print("Halted by drawdown limit. Delete the portfolio file to reset."); return
        time.sleep(o.interval)


def run_sim(o, strat):
    rnd = random.Random(o.seed)
    px = {s: rnd.uniform(50, 400) for s in o.symbols}
    drift = {s: rnd.uniform(-0.0005, 0.001) for s in o.symbols}
    b = PaperBroker(o.cash)
    m = Manager(b, strat, o.alloc, o.max_drawdown, o.fractional, quiet=o.quiet)
    for t in range(1, o.ticks + 1):
        for s in px: px[s] *= 1 + drift[s] + rnd.gauss(0, 0.01)
        eq = m.step(f"tick {t:>4}", dict(px))
    print(f"\nSim done: {o.cash:,.2f} -> {eq:,.2f} ({(eq/o.cash-1)*100:+.2f}%)")


def show_status(path):
    if not os.path.exists(path): raise SystemExit(f"No portfolio at {path} yet.")
    b = PaperBroker(0, path)
    prices = {s: yahoo_bars(s, "1d", "5m")[-1][1] for s in b.s["positions"]}
    eq = b.equity(prices)
    print(f"Cash: {b.s['cash']:,.2f}")
    for s, p in b.s["positions"].items():
        print(f"  {s:<8} {p['qty']:>10g} @ {p['entry']:,.2f} -> {prices[s]:,.2f}  "
              f"P&L {(prices[s]-p['entry'])*p['qty']:+,.2f}")
    start = b.s["start_equity"] or eq
    print(f"Equity: {eq:,.2f}  ({(eq/start-1)*100:+.2f}% since start)"
          + ("  [HALTED]" if b.s["halted"] else ""))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("mode", choices=["backtest", "paper", "alpaca", "sim"])
    a.add_argument("symbols", nargs="*", help="any tickers, e.g. AAPL SPY BTC-USD SHOP.TO")
    a.add_argument("--cash", type=float, default=10000, help="starting cash for backtest/paper/sim")
    a.add_argument("--fast", type=int, default=10, help="fast SMA length (bars)")
    a.add_argument("--slow", type=int, default=30, help="slow SMA length (bars)")
    a.add_argument("--stop-loss", type=float, default=0.05)
    a.add_argument("--take-profit", type=float, default=0.15)
    a.add_argument("--alloc", type=float, default=0.25, help="max fraction of equity per position")
    a.add_argument("--max-drawdown", type=float, default=0.20)
    a.add_argument("--fractional", action="store_true", help="allow fractional shares for stocks (crypto is always fractional)")
    a.add_argument("--range", default="2y", help="backtest history: 1mo 6mo 1y 2y 5y 10y max")
    a.add_argument("--bar", default=None, help="bar size: 1m 5m 15m 1h 1d (default 1d backtest, 5m live)")
    a.add_argument("--interval", type=float, default=60, help="seconds between live checks")
    a.add_argument("--portfolio", default="portfolio.json", help="paper portfolio file")
    a.add_argument("--trade-log", default="trades.csv", help="CSV log of live trades")
    a.add_argument("--status", action="store_true", help="paper: show portfolio and exit")
    a.add_argument("--live", action="store_true", help="alpaca: trade REAL money")
    a.add_argument("--ticks", type=int, default=500, help="sim: number of ticks")
    a.add_argument("--seed", type=int)
    a.add_argument("--quiet", action="store_true", help="backtest/sim: hide individual trades")
    o = a.parse_args()
    o.symbols = [s.upper() for s in o.symbols]
    o.bar = o.bar or ("1d" if o.mode in ("backtest", "sim") else "5m")
    o.warmup_range = "5d" if o.bar.endswith("m") else "1y"

    if o.mode == "paper" and o.status: return show_status(o.portfolio)
    if not o.symbols: a.error("give at least one ticker, e.g. AAPL")
    if o.fast >= o.slow: a.error("--fast must be smaller than --slow")
    strat = Strategy(o.fast, o.slow, o.stop_loss, o.take_profit)

    try:
        if o.mode == "backtest": run_backtest(o, strat)
        elif o.mode == "sim": run_sim(o, strat)
        elif o.mode == "paper": run_live(o, strat, PaperBroker(o.cash, o.portfolio))
        else:
            if o.live and input("REAL MONEY. Type 'yes' to continue: ") != "yes": return
            run_live(o, strat, AlpacaBroker(o.live))
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()

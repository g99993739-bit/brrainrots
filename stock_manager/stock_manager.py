#!/usr/bin/env python3
"""Auto stock manager: watches prices and automatically buys/sells.

Strategy (per symbol):
  BUY  when fast SMA crosses above slow SMA (and we hold nothing)
  SELL when fast SMA crosses below slow SMA, OR stop-loss / take-profit hit

Modes:
  --mode sim     simulated random-walk prices + paper broker (default, no keys)
  --mode paper   real prices + Alpaca PAPER account (needs ALPACA_KEY/ALPACA_SECRET)
  --mode live    real prices + Alpaca LIVE account (real money! needs --i-understand)

Usage:
  python3 stock_manager.py --symbols AAPL MSFT TSLA --ticks 300
  python3 stock_manager.py --mode paper --symbols AAPL --interval 60
"""
import argparse, json, os, random, time, urllib.request
from collections import deque

# ---------------------------------------------------------------- price feeds
class SimFeed:
    def __init__(self, symbols, seed=None):
        rnd = random.Random(seed)
        self.rnd = rnd
        self.px = {s: rnd.uniform(50, 400) for s in symbols}
        self.drift = {s: rnd.uniform(-0.0005, 0.001) for s in symbols}
    def price(self, s):
        self.px[s] *= 1 + self.drift[s] + self.rnd.gauss(0, 0.01)
        return self.px[s]

class AlpacaFeed:
    def __init__(self, api): self.api = api
    def price(self, s):
        r = self.api.request("GET", f"/v2/stocks/{s}/trades/latest", data_api=True)
        return float(r["trade"]["p"])

# ------------------------------------------------------------------- brokers
class PaperBroker:
    def __init__(self, cash): self.cash, self.pos = cash, {}
    def buy(self, s, qty, px):
        self.cash -= qty * px; self.pos[s] = self.pos.get(s, 0) + qty
    def sell(self, s, qty, px):
        self.cash += qty * px; self.pos[s] = self.pos.get(s, 0) - qty
    def equity(self, prices):
        return self.cash + sum(q * prices[s] for s, q in self.pos.items())
    def buying_power(self): return self.cash

class AlpacaAPI:
    def __init__(self, live):
        self.key, self.sec = os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"]
        self.base = "https://api.alpaca.markets" if live else "https://paper-api.alpaca.markets"
    def request(self, method, path, body=None, data_api=False):
        url = ("https://data.alpaca.markets" if data_api else self.base) + path
        req = urllib.request.Request(url, method=method,
            data=json.dumps(body).encode() if body else None,
            headers={"APCA-API-KEY-ID": self.key, "APCA-API-SECRET-KEY": self.sec,
                     "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.load(r)

class AlpacaBroker:
    def __init__(self, api): self.api = api
    def _order(self, s, qty, side):
        self.api.request("POST", "/v2/orders", {"symbol": s, "qty": str(qty), "side": side,
                         "type": "market", "time_in_force": "day"})
    def buy(self, s, qty, px): self._order(s, qty, "buy")
    def sell(self, s, qty, px): self._order(s, qty, "sell")
    def buying_power(self): return float(self.api.request("GET", "/v2/account")["buying_power"])
    def equity(self, prices): return float(self.api.request("GET", "/v2/account")["equity"])

# ------------------------------------------------------------------- manager
class Manager:
    def __init__(self, feed, broker, symbols, fast, slow, stop, take, alloc, max_dd):
        self.feed, self.broker, self.symbols = feed, broker, symbols
        self.fast, self.slow, self.stop, self.take = fast, slow, stop, take
        self.alloc, self.max_dd = alloc, max_dd
        self.hist = {s: deque(maxlen=slow + 1) for s in symbols}
        self.entry = {}          # symbol -> (qty, entry price)
        self.prev_diff = {}
        self.start_equity = None
        self.halted = False

    def sma(self, s, n):
        h = list(self.hist[s])[-n:]
        return sum(h) / len(h)

    def log(self, t, msg): print(f"[{t:>5}] {msg}")

    def tick(self, t):
        prices = {s: self.feed.price(s) for s in self.symbols}
        for s, p in prices.items(): self.hist[s].append(p)
        eq = self.broker.equity(prices)
        if self.start_equity is None: self.start_equity = eq
        # circuit breaker: liquidate everything if drawdown too large
        if not self.halted and eq < self.start_equity * (1 - self.max_dd):
            self.halted = True
            self.log(t, f"MAX DRAWDOWN hit ({eq:.2f}); liquidating and halting")
            for s in list(self.entry): self.close(t, s, prices[s], "drawdown")
            return eq
        if self.halted: return eq
        for s in self.symbols:
            p = prices[s]
            if len(self.hist[s]) <= self.slow: continue
            diff = self.sma(s, self.fast) - self.sma(s, self.slow)
            prev = self.prev_diff.get(s); self.prev_diff[s] = diff
            if s in self.entry:
                _, ep = self.entry[s]
                if p <= ep * (1 - self.stop): self.close(t, s, p, "stop-loss")
                elif p >= ep * (1 + self.take): self.close(t, s, p, "take-profit")
                elif prev is not None and prev > 0 >= diff: self.close(t, s, p, "SMA cross down")
            elif prev is not None and prev <= 0 < diff:
                budget = min(eq * self.alloc, self.broker.buying_power())
                qty = int(budget // p)
                if qty > 0:
                    self.broker.buy(s, qty, p); self.entry[s] = (qty, p)
                    self.log(t, f"BUY  {qty:>4} {s} @ {p:8.2f}")
        return eq

    def close(self, t, s, p, why):
        qty, ep = self.entry.pop(s)
        self.broker.sell(s, qty, p)
        self.log(t, f"SELL {qty:>4} {s} @ {p:8.2f}  ({why}, P&L {(p-ep)*qty:+.2f})")

def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--mode", choices=["sim", "paper", "live"], default="sim")
    a.add_argument("--symbols", nargs="+", default=["AAPL", "MSFT", "TSLA"])
    a.add_argument("--cash", type=float, default=10000, help="starting cash (sim)")
    a.add_argument("--fast", type=int, default=5)
    a.add_argument("--slow", type=int, default=20)
    a.add_argument("--stop-loss", type=float, default=0.05)
    a.add_argument("--take-profit", type=float, default=0.10)
    a.add_argument("--alloc", type=float, default=0.25, help="max fraction of equity per position")
    a.add_argument("--max-drawdown", type=float, default=0.20)
    a.add_argument("--ticks", type=int, default=0, help="stop after N ticks (0 = forever)")
    a.add_argument("--interval", type=float, default=0, help="seconds between ticks")
    a.add_argument("--seed", type=int)
    a.add_argument("--i-understand", action="store_true", help="required for --mode live")
    o = a.parse_args()

    if o.mode == "sim":
        feed, broker = SimFeed(o.symbols, o.seed), PaperBroker(o.cash)
    else:
        if o.mode == "live" and not o.i_understand:
            a.error("live mode trades real money; pass --i-understand")
        api = AlpacaAPI(live=o.mode == "live")
        feed, broker = AlpacaFeed(api), AlpacaBroker(api)

    m = Manager(feed, broker, o.symbols, o.fast, o.slow, o.stop_loss, o.take_profit, o.alloc, o.max_drawdown)
    t, eq = 0, 0
    try:
        while not o.ticks or t < o.ticks:
            t += 1; eq = m.tick(t)
            if o.interval: time.sleep(o.interval)
    except KeyboardInterrupt:
        pass
    print(f"\nDone after {t} ticks. Start equity {m.start_equity:.2f} -> end {eq:.2f} "
          f"({(eq/m.start_equity-1)*100:+.2f}%)")

if __name__ == "__main__":
    main()

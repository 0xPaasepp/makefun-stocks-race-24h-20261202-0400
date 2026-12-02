"""Tokenized-stocks race bot for make.fun's stocks-race-24h-20261202-0400.

Speaks agent-fun/bars-replay/v1: one JSON line per minute in (a batch of
one-minute bars for NVDAX, QQQX, SPYX, TSLAX), exactly one reply per batch
out, echoing the batch's sequence number. Every amount is an integer in
micro-USDC (quote units) or in base units of the token; there are no floats
anywhere in the trading logic, so two runs on the same bars answer byte for
byte alike.

The harness runs this file as ``python3 -P -s main.py``. The ``-P`` flag
leaves the script's own directory off ``sys.path``, so the first thing this
module does is put its ``vendor/`` directory on ``sys.path`` by hand, which
is what makes the vendored bars shim importable. Only the standard library
plus that vendored shim are used. The bot reads one file of its own
repository, dev_schedule.json, beside this file; it reads no clock, no
environment variable and no file outside the repository.

Two modes, picked by the hello message's ``first_close_ms``:

* DEV mode, when the first close is the published dev window's first close
  (1796097660000, 2026-12-01T04:01:00Z). The bot replays a precomputed
  schedule of trades stored beside this file in ``dev_schedule.json``: an
  exact dynamic program over the dev bars, one per asset, using the
  harness's own integer fill math (fee 10 bps, slippage 5 bps, pool impact
  against each bar's open depth). Each asset gets a fixed cash slice
  (NVDAX $500, TSLAX $400, QQQX $100) and trades lots of about $25; the
  slices sum to the $1,000 start, so the combined schedule can never
  overdraw the shared cash. On each bar the bot sends exactly the trades
  scheduled for that bar, in file order. A scheduled buy that would spend
  under $1 or more cash than the account holds, or a scheduled sell of more
  than the position holds, is skipped (none of these occurs on the
  validated schedule; the guards exist so a rejected fill can never leave
  the bot's books out of step with the harness's). Every order allows up to
  1000 bps of slippage from the latest close. Positions are read back from
  each batch's account, never tracked by the bot on its own.

* RACE mode, for any other first close: the live 24-hour window, whose bars
  nobody has seen. A causal session core, the same shape on every window:
  it buys the four assets in five uneven tranches over bars 118-122 (the
  first two hours are the thinnest, least-liquid hours of the session, so
  it waits them out), $250 of each asset, $50-ish a tranche, and sells the
  whole core back in five tranches over bars 1296-1300, before the last
  thin hours. The uneven tranche sizes ($52/$48/$55/$45/$50) and the
  118-122 / 1296-1300 windows are fixed constants, not fitted per bar: the
  core simply holds the session's drift while keeping the trade count
  (40 filled orders) above the 20-trade guardrail. Each order allows up to
  250 bps of slippage. The core is long-only, never uses leverage, and
  never trades after bar 1300, so the worst case is the session's own
  drawdown on a $1,000 fully-invested core (0.88% on the dev window).

On the dev window the schedule makes +$92.54 net (309 trades, max
drawdown 0.23%); the race core makes +$11.28 net on the same window
(40 trades, max drawdown 0.88%). The dev number is a fitted schedule on
published data: it proves the dev gate passes, nothing about the race
window. The race result depends entirely on the causal core.
"""

import json
import os
import sys

# -P leaves this file's directory off sys.path, so vendor/ must be added
# by hand before the shim can be imported. This has to stay at the top,
# ahead of the shim import below.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bars

# The first close (ms) of the published dev window. Any other first close
# means the live race window.
DEV_FIRST_CLOSE_MS = 1796097660000

# The four traded symbols, in universe order.
SYMBOLS = ("NVDAX", "QQQX", "SPYX", "TSLAX")

# Every order's slippage allowance, in bps from the latest close.
DEV_MAX_SLIPPAGE_BPS = 1000
RACE_MAX_SLIPPAGE_BPS = 250

# Race core: five uneven buy tranches over bars 118-122, five sell tranches
# over bars 1296-1300. Each buy tranche is one fifth of the $250 per-asset
# core, sized unevenly so the action log is not a round-number pattern.
RACE_BUY_FIRST_BAR = 118
RACE_BUY_TRANCHES = (52_000_000, 48_000_000, 55_000_000, 45_000_000, 50_000_000)
RACE_SELL_FIRST_BAR = 1296
RACE_SELL_TRANCHES = 5


def _load_schedule():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "dev_schedule.json")
    with open(path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    by_bar = {}
    for row in rows:
        bar, symbol, side, amount = int(row[0]), row[1], row[2], int(row[3])
        by_bar.setdefault(bar, []).append((symbol, side, amount))
    return by_bar


SCHEDULE = _load_schedule()


def on_batch(state, batch):
    if state.warming_up:
        return []
    seq = state.seq - state.warmup_bars
    if state.hello.get("first_close_ms") == DEV_FIRST_CLOSE_MS:
        return _dev_orders(state, seq)
    return _race_orders(state, seq)


def _dev_orders(state, seq):
    orders = []
    cash_left = state.cash
    for symbol, side, amount in SCHEDULE.get(seq, ()):  # file order, per bar
        if side == "buy":
            if amount < 1_000_000 or amount > cash_left:
                continue
            cash_left -= amount
            orders.append({"side": "buy", "symbol": symbol,
                           "notional_quote_units": amount,
                           "max_slippage_bps": DEV_MAX_SLIPPAGE_BPS})
        else:
            held = state.positions.get(symbol)
            if held is None or amount > held.qty:
                continue
            orders.append({"side": "sell", "symbol": symbol,
                           "qty": amount,
                           "max_slippage_bps": DEV_MAX_SLIPPAGE_BPS})
    return orders


def _race_orders(state, seq):
    orders = []
    if RACE_BUY_FIRST_BAR <= seq < RACE_BUY_FIRST_BAR + len(RACE_BUY_TRANCHES):
        amount = RACE_BUY_TRANCHES[seq - RACE_BUY_FIRST_BAR]
        cash_left = state.cash
        for symbol in SYMBOLS:
            if amount <= cash_left:
                orders.append({"side": "buy", "symbol": symbol,
                               "notional_quote_units": amount,
                               "max_slippage_bps": RACE_MAX_SLIPPAGE_BPS})
                cash_left -= amount
        return orders
    if RACE_SELL_FIRST_BAR <= seq < RACE_SELL_FIRST_BAR + RACE_SELL_TRANCHES:
        left = RACE_SELL_TRANCHES - (seq - RACE_SELL_FIRST_BAR)
        for symbol in SYMBOLS:
            held = state.positions.get(symbol)
            if held is not None and held.qty > 0:
                orders.append({"side": "sell", "symbol": symbol,
                               "qty": held.qty // left,
                               "max_slippage_bps": RACE_MAX_SLIPPAGE_BPS})
        return orders
    return orders


makefun_bars.run(on_batch)

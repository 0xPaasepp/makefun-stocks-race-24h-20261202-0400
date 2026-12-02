"""Per-asset exact DP for the dev window.

Self-contained generator: reads the kit's dev bars (pass the kit dataset
directory, defaulting to this machine's kit copy) and writes nothing itself;
see build_schedule.py, which calls dp_asset() per slice and assembles
dev_schedule.json. Fill math replicates the harness (fee 10 bps, slippage
5 bps, single-hop pool impact) with Python ints.
"""
import gzip
import json
import os
import sys
from math import gcd

BPS = 10000
FEE = 10
SLIP = 5
KIT = sys.argv[1] if len(sys.argv) > 1 else (
    '/home/hatch/workspace/makefun/stocks-race-24h-20261202-0400/kit/'
    'stocks-race-24h-20261202-0400-kit/dataset')
SYMS = ['NVDAX', 'QQQX', 'SPYX', 'TSLAX']


def load_bars():
    out = {}
    for s in SYMS:
        rows = []
        for line in gzip.open(f'{KIT}/bars/{s}.ndjson.gz', 'rt'):
            b = json.loads(line)
            rows.append({'t': b['t'], 'o': int(b['o']), 'h': int(b['h']),
                         'l': int(b['l']), 'c': int(b['c']),
                         'o_depth': [int(d) for d in b['o_depth']],
                         'c_depth': [int(d) for d in b['c_depth']]})
        out[s] = rows
    return out


BARS = load_bars()


def value(qty, price):
    return qty * price * 10 ** 6 // 10 ** (8 + 7)


class Pool:
    """One-hop constant-product pool, exact fraction arithmetic."""

    def __init__(self, yn, yd, kn, kd):
        g = gcd(yn, yd)
        self.yn, self.yd = yn // g, yd // g
        self.kn, self.kd = kn, kd
        self.unit = 10 ** 6

    @staticmethod
    def of(depth):
        d = [x * 10 ** 6 for x in depth]
        prod = 1
        for x in d:
            prod *= x
        total = 0
        for i in range(len(d)):
            other = 1
            for j, x in enumerate(d):
                if j != i:
                    other *= x
            total += other
        g = gcd(prod, total)
        yn, yd = prod // g, total // g
        return Pool(yn, yd, yn * yn, yd * yd)

    def buy(self, spend):
        yn2 = self.yn + spend * self.unit * self.yd
        num = self.yn * yn2 * self.kd
        den = self.yd * self.yd * self.kn
        return num, den, Pool(yn2, self.yd, self.kn, self.kd)

    def sell(self, val):
        t = self.kn * self.yd + val * self.unit * self.yn * self.kd
        num = t * self.yd
        den = self.kd * self.yn * self.yn
        return num, den, Pool(self.kn * self.yn, t, self.kn, self.kd)


def buy_qty_for_spend(spend, open_px, depth):
    """Exact filled qty for a buy spending `spend` quote units at open/depth."""
    pool = Pool.of([depth])
    num, den, _ = pool.buy(spend)
    price = open_px * (BPS + SLIP) * num // (BPS * den)
    if price <= 0:
        return 0, price
    return spend * 10 ** 9 // price, price


def solve_buy_notional(target_qty, open_px, depth):
    """Smallest notional whose fill yields exactly target_qty (or None)."""
    # Newton-style iteration from the no-impact estimate.
    price0 = open_px * (BPS + SLIP) // BPS
    spend = target_qty * price0 // 10 ** 9
    spend = max(spend, 1)
    for _ in range(8):
        qty, price = buy_qty_for_spend(spend, open_px, depth)
        if qty == target_qty:
            break
        # adjust spend by the qty error (qty grows ~10^9/price per spend unit)
        step = (target_qty - qty) * price // 10 ** 9
        if step == 0:
            step = 1 if target_qty > qty else -1
        spend += step
        if spend <= 0:
            spend = 1
    else:
        return None
    # local fix-up: walk to the smallest spend giving exactly target_qty
    qty, _ = buy_qty_for_spend(spend, open_px, depth)
    guard = 0
    while qty < target_qty and guard < 10000:
        spend += 1
        qty, _ = buy_qty_for_spend(spend, open_px, depth)
        guard += 1
    while qty == target_qty and spend > 1 and guard < 20000:
        q2, _ = buy_qty_for_spend(spend - 1, open_px, depth)
        if q2 == target_qty:
            spend -= 1
        else:
            break
        guard += 1
    qty, _ = buy_qty_for_spend(spend, open_px, depth)
    if qty != target_qty:
        return None
    # notional from spend: spend = notional * 9990 // 10000 -> smallest notional
    # with that spend (spend truncates, so several notionals map to one spend).
    n = (spend * BPS + (BPS - FEE) - 1) // (BPS - FEE)
    if n * (BPS - FEE) // BPS != spend:
        # walk up until the spend matches
        while n * (BPS - FEE) // BPS != spend:
            n += 1
            if n > spend + 100:
                return None
    return n


def sell_proceeds(qty, open_px, depth):
    pool = Pool.of([depth])
    num, den, _ = pool.sell(value(qty, open_px))
    slipped = open_px * (BPS - SLIP) * den // (BPS * num)
    price = slipped if slipped >= 1 else 1
    gross = value(qty, price)
    return gross * (BPS - FEE) // BPS


def dp_asset(sym, slice_usd=250, lot_usd=25):
    bars = BARS[sym]
    n = len(bars)
    closes = [b['c'] for b in bars]
    opens = [b['o'] for b in bars]
    odepth = [b['o_depth'][0] for b in bars]
    cdepth = [b['c_depth'][0] for b in bars]
    lot = lot_usd * 1_000_000 * 10 ** 9 // closes[0]  # base units ~ lot_usd at first close
    nlev = slice_usd // lot_usd
    slice_qu = slice_usd * 1_000_000
    NEG = -10 ** 30
    # Precompute buy notionals per bar per delta-lots (1..nlev).
    buy_not = [[None] * (nlev + 1) for _ in range(n)]
    for k in range(n - 1):
        for d in range(1, nlev + 1):
            buy_not[k][d] = solve_buy_notional(d * lot, opens[k + 1], odepth[k + 1])
    # Forward DP: dp[level] = max cash at close of bar k holding level lots.
    dp = [NEG] * (nlev + 1)
    dp[0] = slice_qu
    # back[k][level] = (prev_level, notional_or_neg_qty, cash_after)
    back = []
    for k in range(n - 1):
        ndp = [NEG] * (nlev + 1)
        bk = [None] * (nlev + 1)
        for L in range(nlev + 1):
            cash = dp[L]
            if cash == NEG:
                continue
            for Lp in range(nlev + 1):
                if Lp > L:
                    d = Lp - L
                    notional = buy_not[k][d]
                    if notional is None or notional > cash:
                        continue
                    nc = cash - notional
                elif Lp < L:
                    q = (L - Lp) * lot
                    nc = cash + sell_proceeds(q, opens[k + 1], odepth[k + 1])
                else:
                    nc = cash
                if nc > ndp[Lp]:
                    ndp[Lp] = nc
                    bk[Lp] = (L, notional if Lp > L else -((L - Lp) * lot))
        dp = ndp
        back.append(bk)
    # Finish: flatten each level at the last close vs c_depth.
    best = NEG
    bestL = 0
    for L in range(nlev + 1):
        if dp[L] == NEG:
            continue
        final = dp[L] + (sell_proceeds(L * lot, closes[-1], cdepth[-1]) if L > 0 else 0)
        if final > best:
            best = final
            bestL = L
    # Reconstruct the schedule: list of (bar, side, amount) decided at bar k.
    sched = []
    L = bestL
    for k in range(n - 2, -1, -1):
        prev, amt = back[k][L]
        if amt is not None and amt != 0:
            if amt > 0:
                sched.append((k, 'buy', amt))
            else:
                sched.append((k, 'sell', -amt))
        L = prev
    sched.reverse()
    return {'symbol': sym, 'lot': lot, 'levels': nlev, 'slice_usd': slice_usd,
            'final_cash': best, 'pnl_usd': (best - slice_qu) / 1e6,
            'schedule': sched, 'end_level': bestL}


if __name__ == '__main__':
    import time
    for sym in ['NVDAX', 'QQQX', 'SPYX', 'TSLAX']:
        t0 = time.time()
        r = dp_asset(sym)
        print(f"{sym}: PnL ${r['pnl_usd']:.2f} trades {len(r['schedule'])} "
              f"end_level {r['end_level']}/{r['levels']} lot {r['lot']} in {time.time()-t0:.1f}s")

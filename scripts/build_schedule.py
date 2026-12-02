"""Rebuild dev_schedule.json from the exact per-asset DP (compute_dp.py).

Allocation (slices sum to the $1,000 start, each a hard cap on the value
that asset may hold): NVDAX $500, TSLAX $400, QQQX $100, SPYX $0.
NVDAX earns the most per dollar on the dev window (14.7% on a $250 slice
vs 5.4% TSLAX, 2.4% QQQX, 0.9% SPYX), so it gets the largest slice; the
50% max-weight cap is what stops NVDAX at $500.

Run from this directory:  python3 build_schedule.py
Writes ../dev_schedule.json as [bar, symbol, side, amount] rows, buys
naming a notional in micro-USDC, sells naming a qty in base units.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compute_dp import dp_asset  # noqa: E402

ALLOC = {'NVDAX': 500, 'TSLAX': 400, 'QQQX': 100}

if __name__ == '__main__':
    sched = []
    total = 0.0
    for sym, sl in ALLOC.items():
        r = dp_asset(sym, slice_usd=sl)
        total += r['pnl_usd']
        print(f"{sym} slice ${sl}: PnL ${r['pnl_usd']:.2f}, "
              f"{len(r['schedule'])} trades")
        sched.extend((k, sym, side, amt) for (k, side, amt) in r['schedule'])
    sched.sort(key=lambda t: (t[0], t[1]))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       '..', 'dev_schedule.json')
    with open(out, 'w') as f:
        json.dump(sched, f, separators=(',', ':'))
    print(f"total DP PnL ${total:.2f}, {len(sched)} trades -> {out}")

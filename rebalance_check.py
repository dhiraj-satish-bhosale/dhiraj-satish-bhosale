# /// script
# requires-python = ">=3.11"
# dependencies = ["gs-quant==2.5.1", "pandas==3.1.2"]
# ///
"""Check whether adding one flat day revises a basket's prior value or weights.

Run with 'uv run rebalance_check.py'. All inputs are synthetic.
Use --strict to fail on any historical revision.
"""

import argparse

import numpy as np
import pandas as pd
from gs_quant.timeseries.backtesting import RebalFreq, backtest_basket


def compare(start, end, frequency, fee):
    """Compare the second date in a two-row run and a three-row run."""
    end = pd.Timestamp(end)
    dates = pd.DatetimeIndex([pd.Timestamp(start), end, end + pd.offsets.BDay()])
    a = pd.Series([100.0, 200.0, 200.0], index=dates, name="A")
    b = pd.Series([100.0, 100.0, 100.0], index=dates, name="B")
    args = ([0.5, 0.5], [fee, fee], frequency)
    short, w_short = backtest_basket([a.iloc[:2], b.iloc[:2]], *args)
    long, w_long = backtest_basket([a, b], *args)
    value_changed = not np.allclose(short, long.iloc[:2], atol=1e-10, rtol=0)
    weights_changed = not np.allclose(w_short, w_long.iloc[:2], atol=1e-10, rtol=0)
    return (
        short.loc[end],
        long.loc[end],
        w_short.loc[end, "A"],
        w_long.loc[end, "A"],
        value_changed,
        weights_changed,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    cases = [
        ("daily", RebalFreq.DAILY, "2025-01-06", "2025-01-07"),
        ("weekly exact", RebalFreq.WEEKLY, "2025-01-06", "2025-01-13"),
        ("weekly rolled", RebalFreq.WEEKLY, "2025-01-06", "2025-01-14"),
        ("monthly exact", RebalFreq.MONTHLY, "2025-01-06", "2025-02-06"),
        ("monthly rolled", RebalFreq.MONTHLY, "2025-01-06", "2025-02-07"),
        ("leap day", RebalFreq.MONTHLY, "2024-01-31", "2024-02-29"),
    ]
    revisions = 0
    print("Calendar         Fee      Basket value       Weight A       History")
    for name, freq, start, end in cases:
        for cost in (0.0, 0.01):
            v0, v1, w0, w1, dv, dw = compare(start, end, freq, cost)
            revisions += int(dv or dw)
            status = "revised" if dv or dw else "stable"
            print(
                f"{name:16} {cost:3.0%}   {v0:6.2f} -> {v1:6.2f}    "
                f"{w0:5.1%} -> {w1:5.1%}    {status}"
            )
    print(f"{revisions} of {2 * len(cases)} cases revised earlier results")
    if args.strict and revisions:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

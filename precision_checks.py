"""Run with 'python precision_checks.py trades' or 'python precision_checks.py gini'.

Use an environment containing the respective library. No API calls or account
credentials are needed. Exit with status 1 on a mismatch.
"""

import argparse
from itertools import combinations, product
from math import isclose


def check_trades():
    from alpaca.data.models import TradeSet

    trade = {"t": "2025-01-02T15:00:00Z", "p": 10.0, "s": 1}
    failures = 0
    for first in (42, 2**53, 2**63 - 2):
        rows = [dict(trade, i=first), dict(trade, i=first + 1)]
        trades = TradeSet({"AAA": rows, "BBB": [trade]})
        frame = trades.df
        ids = frame.loc["AAA", "id"].tolist()
        expected = [first, first + 1]
        ok = ids == expected and frame.loc["BBB", "id"].isna().all()
        print(f"Expected {expected}, received {ids}")
        failures += int(not ok)
    return failures


def pairwise(target, scores):
    """Weight each correctly or incorrectly ranked pair by its target gap."""
    numerator = denominator = 0
    for i, j in combinations(range(len(target)), 2):
        gap = target[i] - target[j]
        direction = (scores[i] > scores[j]) - (scores[i] < scores[j])
        numerator += gap * direction
        denominator += abs(gap)
    return numerator / denominator


def check_gini():
    import numpy as np
    from causalml.metrics.regression import gini

    targets = [(1, 2, 3, 2), (1, 1, 3, 3), (0, 1, 3, 4), (1, 2, 3, 6)]
    failures = 0
    for offset in (0, 2**52, -2):
        errors = 0
        for target in targets:
            y = np.asarray(target, dtype=float) + offset
            for scores in product(range(3), repeat=4):
                expected = pairwise(target, scores)
                with np.errstate(invalid="ignore", divide="ignore"):
                    actual = gini(y, np.asarray(scores))
                errors += int(
                    not isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
                )
        print(f"Offset {offset} had {errors} mismatches in 324 checks")
        failures += errors
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["trades", "gini"])
    args = parser.parse_args()
    count = check_trades() if args.experiment == "trades" else check_gini()
    raise SystemExit(int(count != 0))

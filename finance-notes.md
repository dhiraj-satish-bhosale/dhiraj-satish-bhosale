# Three ways a time series can mislead a backtest

An analyst asks for a trailing statistic, a return over three observations and a forecast five bars ahead. Each request sounds precise. A library can still choose the wrong rows. These are three small tests I ran on public open-source projects using synthetic data.

## 1. Can tomorrow change yesterday's feature?

In [GS Quant #449](https://github.com/goldmansachs/gs-quant/issues/449), I asked for a three-observation window and a cap one sample standard deviation above the mean. On the third date the input was [0, 0, 9]. The upper bound was 3 + √27, or about 8.196.

```python
import pandas as pd
from gs_quant.timeseries.helper import Window
from gs_quant.timeseries.statistics import winsorize

x = pd.Series([0., 0., 9., 100.], index=pd.date_range("2025-01-06", periods=4))
for sample in (x.iloc[:3], x):
    print(winsorize(sample, limit=1., w=Window(3, 0)).iloc[2])
```

The first call returned **8.196**. With the fourth date included, the same third date returned **9.0**. The [implementation I tested](https://github.com/goldmansachs/gs-quant/blob/3c41af62822a5aea08e9ccb6c6fa04306d3ee165/gs_quant/timeseries/statistics.py#L802) calculated both bounds over the full input.

For a trailing feature, appending later bars should leave earlier values unchanged. Full-sample clipping can still be useful for retrospective analysis. The question for maintainers is how an explicit window should affect those two behaviors.

### The same test catches a missing rebalance

In [GS Quant #450](https://github.com/goldmansachs/gs-quant/issues/450), I started with 50 in each of two assets. One doubled in a week. The other stayed flat. Restoring equal weights means trading 25 on each side. At a synthetic 1% cost per side, that costs 0.50.

| Last date supplied | Value on January 13 | First asset’s weight on January 13 |
| --- | ---: | ---: |
| January 13, the weekly rebalance | 150.00 | 66.7% |
| January 14, both prices unchanged | 149.50 | 50.0% |

The [schedule filter](https://github.com/goldmansachs/gs-quant/blob/3c41af62822a5aea08e9ccb6c6fa04306d3ee165/gs_quant/timeseries/backtesting.py#L98) excluded a rebalance exactly on the final date. At zero cost, both values were 150.00. Only the weights revealed the problem.

The [reproduction](rebalance_check.py) runs six calendars at two fee levels. With GS Quant 2.5.1, six of the twelve cases revised earlier results. Those were the exact weekly, exact monthly and leap-day boundaries at both fee levels. Daily schedules and dates rolled forward to the next observation stayed stable. Including the final date in a local checkout kept all twelve stable.

From this repository, run `uv run --python 3.11 rebalance_check.py`. Add `--strict` to exit with an error on any revision. The script uses synthetic prices and needs no market data credentials.

## 2. Did the portfolio earn zero, or is the observation missing?

In [Qlib #2472](https://github.com/microsoft/qlib/pull/2472), I used an artificial three-period year to make the annualization easy to check. Multiplying 1.10 × 0.95 × 1.08 gives 1.1286.

| Observed path | Original annualized return | Proposed |
| --- | ---: | ---: |
| +10%, −5%, +8% | 12.86% | 12.86% |
| +10%, missing, −5%, +8% | 9.50% | 12.86% |
| +10%, −5%, +8%, missing | Undefined | 12.86% |
| +10%, **0%**, −5%, +8% | 9.50% | 9.50% |

The cumulative product skipped the gap but the exponent counted its row. A trailing gap also left the terminal value undefined. The proposal measures time in observed returns. A known flat period counts. Calendar-time analysis requires a separate convention for missing intervals.

The [six regression tests](https://github.com/microsoft/qlib/pull/2472/files) include mean, volatility, information ratio and drawdown. I ran the focused suite with the Qlib wheel's native extensions, without a full market-data pipeline.

## 3. Did the model really predict five steps ahead?

In [sktime #12580](https://github.com/sktime/sktime/pull/12580), I used a predictor that returns its step count. Asking for bars 2 and 5 produced values 1 and 2 at the requested timestamps. The timestamps looked correct. The autoregressive model had only advanced twice.

The proposed wrapper generates the path up to the furthest requested bar and then selects rows. Given the same starting state and sampling seed, these two calls should agree on a regular grid.

```python
dense = forecaster.predict(fh=[1, 2, 3, 4, 5])
sparse = forecaster.predict(fh=[2, 5])
pd.testing.assert_frame_equal(sparse, dense.iloc[[1, 4]], check_freq=False)
```

I checked the proposed wrapper with 14 offline tests. A five-minute grid cannot tell us when an exchange closes. By default, the patch rejects timestamps beyond the model’s forecast limit. With `use_absolute_calendar=True`, the caller supplies every future timestamp. I checked that the same 15:55 cutoff and next-day request generated exactly two bars at 09:00 and 09:05 with both 12 and 400 historical observations.

Other cases check durations on five-minute periods and forecasts after a weekend. One business day from Saturday lands on Monday. One business hour from Sunday evening lands at 10 a.m. on Monday for a calendar that opens at 9 a.m.

I also ran a separate CPU comparison using a tiny randomly initialized Kronos network and tokenizer on 20 five-minute bars. Open, high, low and close matched. The experiment checks alignment. It says nothing about trading performance or the accuracy of pretrained weights.

These investigations and proposed changes were prepared with AI assistance. The linked upstream discussions show review and merge status.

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

I checked the wrapper with eight offline tests. Two cases came from review. One checks that a five-minute forecast can start at the next session instead of continuing overnight. The other checks that a business-day forecast starting from a Saturday keeps Monday as the first step.

I also ran a separate CPU comparison using a tiny randomly initialized Kronos network and tokenizer on 20 five-minute bars. Open, high, low and close matched. The experiment checks alignment. It says nothing about trading performance or the accuracy of pretrained weights.

These investigations and proposed changes were prepared with AI assistance. The linked upstream discussions show review and merge status.

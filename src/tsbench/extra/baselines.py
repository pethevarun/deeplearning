"""Baselines. Every function sees ONLY one series' training values."""
import time, warnings
import numpy as np
from statsmodels.tsa.stattools import acf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing

def naive1(y, h, m=1):
    return np.repeat(float(y[-1]), h)

def snaive(y, h, m):
    if m <= 1 or len(y) < m:
        return naive1(y, h)
    return np.asarray(y[-m:], float)[np.arange(h) % m]

def is_seasonal(y, m, tcrit=1.645):
    """M4 benchmark test: 90% two-sided ACF test at lag m."""
    n = len(y)
    if m <= 1 or n < 3 * m:
        return False
    r = acf(y, nlags=m, fft=False)
    limit = tcrit * np.sqrt((1 + 2 * np.sum(r[1:m] ** 2)) / n)
    return bool(abs(r[m]) > limit)

def naive2(y, h, m):
    y = np.asarray(y, float)
    if not is_seasonal(y, m):
        return naive1(y, h)
    si = seasonal_decompose(y, model="multiplicative", period=m).seasonal
    n = len(y)
    fut = si[n - m + (np.arange(h) % m)]
    return y[-1] / si[-1] * fut

def ets_damped(y, h, m):
    y = np.asarray(y, float)
    seasonal = "add" if (m > 1 and len(y) >= 2 * m) else None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal=seasonal,
                                       seasonal_periods=m if seasonal else None,
                                       initialization_method="estimated").fit()
            f = np.asarray(fit.forecast(h), float)
        if np.all(np.isfinite(f)):
            return f
    except Exception:
        pass
    return naive1(y, h)          # counted as fallback by run_model

MODELS = {"naive1": naive1, "snaive": snaive, "naive2": naive2, "ets_damped": ets_damped}

def run_model(data, name):
    """Uses data.train only. Returns (y_hat (n,h), fit_seconds, n_fallback)."""
    fn = MODELS[name]
    t0 = time.time()
    out = np.vstack([fn(y, data.horizon, data.m) for y in data.train])
    return out, time.time() - t0
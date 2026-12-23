from __future__ import annotations
import warnings
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from .splits import train_slice

M = 24
ETS_WINDOW = 28 * 24      # last 28 days
ARIMA_WINDOW = 56 * 24    # last 56 days


def seasonal_naive(train, h, m=M):
    last = np.asarray(train, float)[-m:]
    return np.tile(last, int(np.ceil(h / m)))[:h]


def fourier_terms(t, K, m=M):
    t = np.asarray(t, float)
    cols = []
    for k in range(1, K + 1):
        cols += [np.sin(2 * np.pi * k * t / m), np.cos(2 * np.pi * k * t / m)]
    return np.column_stack(cols)


def _check(fc, h):
    fc = np.asarray(fc, float)
    if fc.shape != (h,) or not np.all(np.isfinite(fc)):
        raise ValueError("non-finite or wrong-shape forecast")
    return fc


def ets_forecast(train, h, window=ETS_WINDOW, m=M):
    y = np.asarray(train, float)[-window:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ExponentialSmoothing(
            y, trend="add", damped_trend=True, seasonal="add",
            seasonal_periods=m, initialization_method="estimated",
        ).fit()
        return _check(res.forecast(h), h)


def arima_forecast(train, h, order=(1, 0, 1), K=3, window=ARIMA_WINDOW, m=M):
    y = np.asarray(train, float)[-window:]
    n = len(y)
    X = fourier_terms(np.arange(n + h), K, m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trend = "c" if order[1] == 0 else None
        res = SARIMAX(y, exog=X[:n], order=order, trend=trend,
                      enforce_stationarity=False,
                      enforce_invertibility=False).fit(disp=False, maxiter=100)
        return _check(res.forecast(h, exog=X[n:]), h)


def forecast_at_origin(series, origin, fn, h, **kw):
    """Only path to training data: train_slice(series, origin)."""
    train = train_slice(series, origin).to_numpy()
    return fn(train, h, **kw)


def forecast_with_fallback(series, origin, fn, h, **kw):
    """Returns (forecast, fell_back, error_message)."""
    try:
        return forecast_at_origin(series, origin, fn, h, **kw), False, ""
    except Exception as e:  # noqa: BLE001
        train = train_slice(series, origin).to_numpy()
        return seasonal_naive(train, h), True, repr(e)


def tune_arima(series, val_origins, orders, Ks, h=720, scale_fn=None):
    """Pick (order, K) by mean scaled MAE on validation origins only."""
    best, best_score, table = None, np.inf, []
    for order in orders:
        for K in Ks:
            errs = []
            for o in val_origins:
                hh = min(h, val_end_for(series, o))
                y = series.iloc[o:o + hh].to_numpy()
                fc, fb, _ = forecast_with_fallback(
                    series, o, arima_forecast, len(y), order=order, K=K)
                scale = scale_fn(train_slice(series, o).to_numpy()) if scale_fn else 1.0
                errs.append(np.mean(np.abs(y - fc)) / scale + (1e3 if fb else 0))
            score = float(np.mean(errs))
            table.append((order, K, score))
            if score < best_score:
                best, best_score = (order, K), score
    return best, best_score, table


def val_end_for(series, origin):
    from .config import VAL_END
    return max(1, VAL_END - origin)


def tune_configs(series, val_origins, fn, configs, scale_fn, h=720):
    """Pick the kwargs dict with the lowest mean scaled MAE on validation origins.
    Windows are cut at VAL_END, so no test rows are used."""
    table = []
    for cfg in configs:
        errs = []
        for o in val_origins:
            y = series.iloc[o:o + min(h, val_end_for(series, o))].to_numpy()
            fc, fb, _ = forecast_with_fallback(series, o, fn, len(y), **cfg)
            scale = scale_fn(train_slice(series, o).to_numpy())
            errs.append(np.mean(np.abs(y - fc)) / scale + (1e3 if fb else 0))
        table.append((cfg, float(np.mean(errs))))
    best = min(table, key=lambda r: r[1])
    return best[0], best[1], table

def usable_windows(days, max_rows, m=M):
    """Split window sizes (in days) into those that fit in max_rows and those that don't."""
    ok = [d for d in days if d * 24 <= max_rows]
    skipped = [d for d in days if d * 24 > max_rows]
    return ok, skipped
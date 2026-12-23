import numpy as np, pandas as pd, pytest
from tsbench import baselines as B

ORIGIN = 3000


@pytest.fixture
def series():
    idx = pd.date_range("2016-07-01", periods=3500, freq="h")
    t = np.arange(3500)
    rng = np.random.default_rng(0)
    return pd.Series(10 + 3*np.sin(2*np.pi*t/24) + rng.normal(0, .3, 3500), index=idx)


@pytest.mark.parametrize("fn,kw", [
    (B.ets_forecast, {}),
    (B.arima_forecast, dict(order=(1, 0, 0), K=2, window=500)),
    (lambda tr, h: B.seasonal_naive(tr, h), {}),
])
def test_future_values_do_not_change_forecast(series, fn, kw):
    a = B.forecast_at_origin(series, ORIGIN, fn, 48, **kw)
    s2 = series.copy()
    s2.iloc[ORIGIN:] = 1e9
    b = B.forecast_at_origin(s2, ORIGIN, fn, 48, **kw)
    np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-3)


def test_train_length_is_exactly_origin(series):
    seen = {}
    B.forecast_at_origin(series, ORIGIN, lambda tr, h: seen.setdefault("n", len(tr)) and np.zeros(h), 5)
    assert seen["n"] == ORIGIN


def test_fallback_on_failure(series):
    def boom(tr, h): raise RuntimeError("x")
    fc, fb, _ = B.forecast_with_fallback(series, ORIGIN, boom, 48)
    assert fb and len(fc) == 48

def test_function_receives_exactly_the_past(series):
    seen = {}

    def spy(tr, h):
        seen["train"] = tr.copy()
        return np.zeros(h)

    s2 = series.copy()
    s2.iloc[ORIGIN:] = 1e9
    B.forecast_at_origin(s2, ORIGIN, spy, 5)
    np.testing.assert_array_equal(seen["train"], series.iloc[:ORIGIN].to_numpy())
    assert seen["train"].max() < 1e6
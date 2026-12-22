import numpy as np, pandas as pd, pytest
from tsbench import gbm

PARAMS = dict(max_depth=3, n_estimators=30, learning_rate=0.1,
              min_child_weight=1, row_rate=0.01)

def _series(n=3000):
    idx = pd.date_range("2016-07-01", periods=n, freq="h")
    r = np.random.default_rng(0)
    return pd.Series(10 + 3*np.sin(2*np.pi*np.arange(n)/24) + r.normal(0, .3, n), index=idx)

@pytest.mark.parametrize("variant", gbm.VARIANTS)
@pytest.mark.parametrize("bad", [1e9, np.nan])
def test_corrupting_future_changes_nothing(variant, bad):
    s, origin = _series(), 2000
    s2 = s.copy(); s2.iloc[origin:] = bad
    a, fa = gbm.forecast_at_origin(s, origin, variant, 48, PARAMS, seed=1, n_jobs=1)
    b, fb = gbm.forecast_at_origin(s2, origin, variant, 48, PARAMS, seed=1, n_jobs=1)
    assert not fa and not fb
    np.testing.assert_array_equal(a, b)

def test_direct_pairs_end_before_origin():
    for origin in (1500, 2000, 11520):
        s, k = gbm.sample_direct_pairs(origin, 0.01, np.random.default_rng(0))
        assert (s + k - 1 <= origin - 1).all()
        assert (s - gbm.MAX_LB >= 0).all() and (k >= 1).all() and (k <= 720).all()

def test_recursive_rows_end_before_origin():
    y = _series(1000)
    X, t, s = gbm.rec_training_set(y.to_numpy(), y.index)
    assert s.max() == len(y) - 1 and len(X) == len(t)

def test_fallback_records(monkeypatch):
    monkeypatch.setattr(gbm, "forecast", lambda *a, **k: (_ for _ in ()).throw(RuntimeError()))
    s = _series()
    pred, fb = gbm.forecast_at_origin(s, 2000, "xgb_rec", 48)
    assert fb and len(pred) == 48
    np.testing.assert_array_equal(pred[:24], s.iloc[1976:2000].to_numpy())
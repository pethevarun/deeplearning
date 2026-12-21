import numpy as np, pandas as pd, pytest
from tsbench.config import *
from tsbench.splits import get_origins, train_slice
from tsbench.metrics import mase, mase_scale, smape, rmse, coverage, width
from tsbench.schema import build_frame, validate_forecast

@pytest.fixture
def series():
    n = TEST_END
    idx = pd.date_range("2016-07-01", periods=n, freq="h")
    t = np.arange(n)
    rng = np.random.default_rng(0)
    return pd.Series(10 + 5*np.sin(2*np.pi*t/24) + rng.normal(0, .3, n), index=idx, name="ETTh1")

def snaive(train, h):
    return np.tile(train.values[-SEASON:], H_MAX // SEASON + 1)[:h]

def good_frame(series):
    origins = get_origins()
    preds = {o: snaive(train_slice(series, o), H_MAX) for o in origins}
    return build_frame(series, "ETTh1", "snaive", 0, origins, preds)

def test_origins_frozen():
    o = get_origins()
    assert o[0] == 11520 and o[-1] == 13680 and len(o) == 10
    assert all(x + H_MAX <= TEST_END for x in o)

def test_mase_hand_example():
    train = np.array([1, 2, 3, 4, 5, 6.0]); s = mase_scale(train, m=2)
    assert s == 2.0
    assert mase([3, 3], [1, 5], s) == 1.0

def test_metrics_basic():
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))
    assert coverage([1, 5], [0, 0], [2, 2]) == 0.5
    assert width([0, 1], [2, 5]) == 3.0
    assert smape([1], [1]) == pytest.approx(0, abs=1e-6)

def test_snaive_mase_near_one_on_clean_season(series):
    o = get_origins()[0]; sc = mase_scale(train_slice(series, o).values)
    y = series.values[o:o+24]; f = snaive(train_slice(series, o), 24)
    assert 0 < mase(y, f, sc) < 3

def test_train_slice_never_includes_origin(series):
    for o in get_origins():
        assert train_slice(series, o).index.max() < series.index[o]

def test_valid_frame_passes(series):
    assert validate_forecast(good_frame(series), series)

def test_detects_leakage_and_bad_ytrue(series):
    df = good_frame(series); bad = df.copy(); bad["ds"] = bad["ds"] - pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="LEAKAGE|ds != origin"): validate_forecast(bad, series)
    bad = df.copy(); bad["y_true"] = bad["y_true"] * 2
    with pytest.raises(ValueError, match="y_true"): validate_forecast(bad, series)

def test_detects_nan_missing_steps_wrong_origins(series):
    df = good_frame(series)
    b = df.copy(); b.loc[0, "y_hat"] = np.nan
    with pytest.raises(ValueError, match="NaN"): validate_forecast(b, series)
    with pytest.raises(ValueError, match="steps"): validate_forecast(df.iloc[:-5], series)
    with pytest.raises(ValueError, match="origins"):
        validate_forecast(df[df["origin"] != df["origin"].iloc[0]], series)

def test_interval_checks(series):
    df = good_frame(series); df["lo_80"] = df["y_hat"] + 1; df["hi_80"] = df["y_hat"] + 2
    with pytest.raises(ValueError, match="outside"): validate_forecast(df, series)

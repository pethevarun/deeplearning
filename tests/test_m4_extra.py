import dataclasses
import numpy as np, pandas as pd
import pytest
from tsbench.metrics import mase_scale, mase, smape
from tsbench.extra.m4 import load_m4, SPEC
from tsbench.extra.baselines import run_model, MODELS
from tsbench.extra.m4_io import build_m4_frame, validate_m4_forecast
from tsbench.extra.monash import parse_tsf



def test_loader_lengths_no_nan(fake_cache):
    d = load_m4("Quarterly", cache=fake_cache, download=False)
    assert [len(t) for t in d.train] == [30, 22, 40]
    assert d.test.shape == (3, 8) and d.horizon == 8 and d.m == 4
    assert all(np.isfinite(t).all() for t in d.train) and np.isfinite(d.test).all()

@pytest.mark.parametrize("name", list(MODELS))
def test_forecasts_ignore_test_values(fake_cache, name):
    d = load_m4("Quarterly", cache=fake_cache, download=False)
    bad = dataclasses.replace(d, test=d.test * 1e6 + 12345)
    a, _ = run_model(d, name)
    b, _ = run_model(bad, name)
    np.testing.assert_array_equal(a, b)

def test_metrics_hand_example():
    train = [1, 3, 2, 6]               # |diffs| m=1: 2,1,4 -> mean 7/3
    assert mase_scale(train, 1) == pytest.approx(7 / 3)
    y, f = np.array([10., 20.]), np.array([12., 15.])
    assert mase(y, f, 2.0) == pytest.approx(1.75)            # mean(2,5)/2
    assert smape(y, f) == pytest.approx(100 * np.mean([4 / 22, 10 / 35]))

def test_validator_catches_bad_ytrue(fake_cache):
    d = load_m4("Quarterly", cache=fake_cache, download=False)
    yh, _ = run_model(d, "naive1")
    df = build_m4_frame(d, "naive1", 0, yh, np.ones(3))
    assert validate_m4_forecast(df, d)
    df.loc[0, "y_true"] += 1
    with pytest.raises(ValueError):
        validate_m4_forecast(df, d)

def test_tsf_parser():
    txt = "@attribute series_name string\n@horizon 2\n@data\nT1:1,2,?,4\nT2:5,6,7\n"
    s, meta = parse_tsf(txt)
    assert meta["horizon"] == 2 and len(s) == 2 and np.isnan(s[0]["values"][2])
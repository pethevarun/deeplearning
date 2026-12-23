import numpy as np, torch
from tsbench.deep.windows import Scaler, WindowDataset, train_starts, val_starts
from tsbench.deep.nbeats import NBeats
from tsbench.deep.train import predict_origins


def _vals(n=14400):
    return np.random.default_rng(0).normal(10, 3, n).cumsum() / 50 + 10


def test_corrupting_origin_onward_leaves_forecast_unchanged():
    v, o, L = _vals(), 11520, 168
    sc = Scaler.fit(v[:8640])
    for norm in (False, True):
        torch.manual_seed(0)
        m = NBeats(L, 720, n_blocks=2, width=16, norm=norm)
        p1, _ = predict_origins(m, v, sc, [o], L, "cpu")
        v2 = v.copy(); v2[o:] = 1e9
        v3 = v.copy(); v3[o:] = np.nan
        for bad in (v2, v3):
            p2, _ = predict_origins(m, bad, sc, [o], L, "cpu")
            assert np.array_equal(p1[o], p2[o])


def test_scaler_uses_train_rows_only():
    v = _vals(); v[8640:] += 1000
    sc = Scaler.fit(v[:8640])
    assert np.isclose(sc.mean, v[:8640].mean()) and np.isclose(sc.std, v[:8640].std())


def test_no_train_target_beyond_8639():
    for L in (168, 336, 720, 1440):
        ds = WindowDataset(_vals(), train_starts(L), L)
        assert ds.max_target_index() == 8639
        vd = WindowDataset(_vals(), val_starts(L), L)
        assert vd.min_target_index() >= 8640 and vd.max_target_index() <= 11519


def test_forward_shape_and_residual_blocks():
    for norm in (False, True):
        m = NBeats(168, 720, n_blocks=3, width=16, norm=norm)
        out = m(torch.randn(4, 168))
        assert out.shape == (4, 720) and torch.isfinite(out).all()
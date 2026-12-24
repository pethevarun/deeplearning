import numpy as np, pytest, torch
from tsbench.deep import patchtst as pt
from tsbench.deep.common import (Scaler, WindowDataset, train_starts, val_starts,
                                 predict_origins, sample_configs)

VARIANTS = ["patchtst", "patchtst_norevin"]

def _vals(n=14400):
    return np.random.default_rng(0).normal(10, 3, n).cumsum() / 50 + 10

def _cfg(v="patchtst", **kw):
    s = pt.get_spec(v)
    return {**s.default_cfg, **s.smoke_cfg, **kw}

@pytest.mark.parametrize("variant", VARIANTS)
def test_a_corrupting_origin_onward_leaves_forecast_unchanged(variant):
    v, o, cfg = _vals(), 11520, _cfg(variant)
    sc = Scaler.fit(v[:8640]); torch.manual_seed(0)
    m = pt.get_spec(variant).build(cfg)
    p1, _ = predict_origins(m, v, sc, [o], cfg["L"], "cpu")
    for bad in (1e9, np.nan):
        v2 = v.copy(); v2[o:] = bad
        p2, _ = predict_origins(m, v2, sc, [o], cfg["L"], "cpu")
        assert np.array_equal(p1[o], p2[o])

def test_b_scaler_uses_train_rows_only():
    v = _vals(); v[8640:] += 1000
    sc = Scaler.fit(v[:8640])
    assert np.isclose(sc.mean, v[:8640].mean()) and np.isclose(sc.std, v[:8640].std())

def test_c_no_train_target_beyond_8639():
    for L in (96, 336, 512):
        tr = WindowDataset(_vals(), train_starts(L), L)
        va = WindowDataset(_vals(), val_starts(L), L)
        assert tr.max_target_index() == 8639
        assert va.min_target_index() >= 8640 and va.max_target_index() <= 11519

@pytest.mark.parametrize("L,P,S,expected", [(336, 16, 8, 41), (512, 16, 8, 63), (336, 24, 12, 27)])
@pytest.mark.parametrize("variant", VARIANTS)
def test_d_patch_count_and_output_shape(variant, L, P, S, expected):
    assert torch.zeros(2, L).unfold(1, P, S).shape[1] == expected == pt.n_patches(L, P, S)
    spec = pt.get_spec(variant)
    m = spec.build({**spec.default_cfg, "L": L, "patch": (P, S)}).eval()
    assert m.n_patches == expected
    out = m(torch.randn(3, L))
    assert out.shape == (3, 720) and torch.isfinite(out).all()

def test_e_revin_restores_scale_exactly():
    x = torch.tensor([[1., 2., 3., 4.], [100., 100., 100., 100.5], [-5., 0., 5., 10.]])
    xn, mean, std = pt.revin_norm(x)
    assert torch.allclose(xn.mean(1), torch.zeros(3), atol=1e-4)
    assert torch.allclose(xn[[0, 2]].std(1, unbiased=False), torch.ones(2), atol=1e-3)
    assert torch.allclose(pt.revin_denorm(xn, mean, std), x, atol=1e-4)

def test_e_revin_model_follows_level_and_scale_but_norevin_does_not():
    x = torch.randn(4, 96)
    torch.manual_seed(0); m_on = pt.get_spec("patchtst").build(_cfg("patchtst")).eval()
    torch.manual_seed(0); m_off = pt.get_spec("patchtst_norevin").build(_cfg("patchtst_norevin")).eval()
    with torch.no_grad():
        assert torch.allclose(m_on(3 * x + 5), 3 * m_on(x) + 5, rtol=1e-3, atol=1e-3)
        assert not torch.allclose(m_off(3 * x + 5), 3 * m_off(x) + 5, rtol=1e-3, atol=1e-3)

def test_f_invalid_combinations_are_rejected():
    assert pt.check_patch(512, 24, 12) is not None and "488" not in "" and pt.check_patch(512, 24, 12).endswith("!= 0")
    assert pt.check_patch(100, 200, 8) is not None
    assert pt.check_patch(336, 16, 8) is None and pt.check_patch(512, 16, 8) is None and pt.check_patch(336, 24, 12) is None
    spec = pt.get_spec("patchtst")
    with pytest.raises(ValueError):
        spec.build({**spec.default_cfg, "L": 512, "patch": (24, 12)})
    with pytest.raises(ValueError):
        spec.build({**spec.default_cfg, "d_model": 64, "n_heads": 5})
    assert spec.check_cfg(spec.default_cfg) is None

@pytest.mark.parametrize("variant", VARIANTS)
def test_f_sampler_never_returns_invalid(variant):
    spec = pt.get_spec(variant)
    for seed in range(5):
        cfgs = sample_configs(spec, n=12, rng_seed=seed)
        assert len(cfgs) == 12 and cfgs[0] == dict(spec.default_cfg)
        assert all(spec.check_cfg(c) is None for c in cfgs)


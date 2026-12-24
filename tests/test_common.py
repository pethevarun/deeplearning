import numpy as np, pytest, torch
from tsbench.schema import META_REQUIRED
from tsbench.deep.common import Scaler, get_spec, fit, predict_origins, build_meta

VARIANTS = ["nbeats", "nbeats_norm", "dlinear", "dlinear_norm", "patchtst", "patchtst_norevin"]

def _vals(n=14400):
    return np.random.default_rng(0).normal(10, 3, n).cumsum() / 50 + 10

def _cfg(variant):
    s = get_spec(variant); return {**s.default_cfg, **s.smoke_cfg}

@pytest.mark.parametrize("variant", VARIANTS)
def test_forward_shape(variant):
    cfg = _cfg(variant)
    out = get_spec(variant).build(cfg)(torch.randn(3, cfg["L"]))
    assert out.shape == (3, 720) and torch.isfinite(out).all()

@pytest.mark.parametrize("variant", VARIANTS)
def test_forecast_ignores_rows_from_origin(variant):
    v, o, cfg = _vals(), 11520, _cfg(variant)
    sc = Scaler.fit(v[:8640]); torch.manual_seed(0)
    m = get_spec(variant).build(cfg)
    p1, _ = predict_origins(m, v, sc, [o], cfg["L"], "cpu")
    for bad_val in (1e9, np.nan):
        v2 = v.copy(); v2[o:] = bad_val
        p2, _ = predict_origins(m, v2, sc, [o], cfg["L"], "cpu")
        assert np.array_equal(p1[o], p2[o])

def test_fit_checkpoint_history_determinism(tmp_path):
    v = _vals(); sc = Scaler.fit(v[:8640]); scaled = sc.transform(v[:11520])  # test rows not even passed
    cfg = _cfg("dlinear")
    r1 = fit(cfg, scaled, "dlinear", 0, "cpu", ckpt_path=tmp_path / "a.pt", max_epochs=2)
    r2 = fit(cfg, scaled, "dlinear", 0, "cpu", max_epochs=2)
    assert (tmp_path / "a.pt").exists()
    assert {"epoch", "train_loss", "val_loss", "epoch_seconds"} <= set(r1["history"][0])
    assert r1["history"][-1]["val_loss"] == pytest.approx(r2["history"][-1]["val_loss"], rel=1e-5)
    m = get_spec("dlinear").build(cfg); m.load_state_dict(torch.load(tmp_path / "a.pt")["state"])
    x = torch.randn(2, cfg["L"])
    assert torch.allclose(m.eval()(x), r1["model"].eval()(x), atol=1e-6)

def test_meta_has_required_and_cost_fields():
    res = dict(fit_seconds=3.0, cfg={"L": 168}, n_params=10, epochs=4, best_val_loss=0.5)
    tuning = dict(tuning_seconds=99.0, candidates=[{}] * 12)
    for seed in (0, 1):
        m = build_meta(variant="dlinear", dataset="ETTh1", seed=seed, res=res, device="cpu",
                       inference_seconds=0.1, n_fallbacks=0, tuning=tuning)
        assert all(k in m for k in META_REQUIRED)
        assert m["tuning_seconds"] == (99.0 if seed == 0 else 0.0)
        assert m["tuning_shared_from_seed"] == (None if seed == 0 else 0)
        assert m["tuning_candidates"] == 12 and m["n_parameters"] == 10
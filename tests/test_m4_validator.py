import copy
import numpy as np, pytest
from tsbench.metrics import mase_scale
from tsbench.extra.m4 import load_m4, subset, sample_indices
from tsbench.extra.baselines import run_model
from tsbench.extra.m4_eval import series_scales, evaluate_group, MissingNaive2Error
from tsbench.extra.m4_io import build_m4_frame, validate_m4_forecast, write_m4_forecasts

def make(fake_cache, tmp_path, sampled=False, models=("naive1", "naive2")):
    full = load_m4("Quarterly", cache=fake_cache, download=False)
    sel = sample_indices(3, 2 if sampled else None, 0)
    d = subset(full, [full.ids[i] for i in sel])
    sc = series_scales(d)
    for name in models:
        yh, sec = run_model(d, name)
        meta = dict(model=name, dataset="m4_Quarterly", frequency="Quarterly", n_series=len(d.ids), seed=0,
                    fit_seconds=sec, device="cpu", horizon=8, m=4, hyperparameters={},
                    sample_ids=list(d.ids) if sampled else "full",
                    sample_n=2 if sampled else None, sample_seed=0 if sampled else None)
        df = build_m4_frame(d, name, 0, yh, sc)
        write_m4_forecasts(df, meta, full, out_dir=tmp_path)
    return df, meta, full, d

def test_valid_full_and_sampled(fake_cache, tmp_path):
    for s in (False, True):
        df, meta, full, _ = make(fake_cache, tmp_path, s)
        assert validate_m4_forecast(df, meta, full)

def _wrong_m(df, meta, d):
    df["scale"] = np.repeat([mase_scale(y, 1) for y in d.train], 8)
def _wrong_scale(df, meta, d): df["scale"] *= 1.0001
def _missing_step(df, meta, d): return df.drop(index=3)
def _shift_y(df, meta, d): df["y_true"] = np.roll(df["y_true"].to_numpy(), 1)
def _nan(df, meta, d): df.loc[2, "y_hat"] = np.nan
def _dup(df, meta, d): df.loc[8:15, "series_id"] = df.loc[0, "series_id"]
def _horizon(df, meta, d): meta["horizon"] = 9
def _m_meta(df, meta, d): meta["m"] = 12
def _ids(df, meta, d): meta["sample_ids"] = ["Q0", "Q1"]
def _ntrain(df, meta, d): df["n_train"] += 1

@pytest.mark.parametrize("mut", [_wrong_m, _wrong_scale, _missing_step, _shift_y, _nan, _dup,
                                 _horizon, _m_meta, _ids, _ntrain])
def test_validator_rejects(fake_cache, tmp_path, mut):
    df, meta, full, d = make(fake_cache, tmp_path)
    df, meta = df.copy(), copy.deepcopy(meta)
    out = mut(df, meta, d)
    df = df if out is None else out
    with pytest.raises(ValueError):
        validate_m4_forecast(df.reset_index(drop=True), meta, full)

def test_owa_requires_naive2(fake_cache, tmp_path):
    make(fake_cache, tmp_path, models=("naive1",))
    with pytest.raises(MissingNaive2Error):
        evaluate_group("Quarterly", ["naive1"], out_dir=tmp_path)

def test_owa_naive2_is_one(fake_cache, tmp_path):
    make(fake_cache, tmp_path)
    out = evaluate_group("Quarterly", ["naive2", "naive1"], out_dir=tmp_path)
    assert out.loc[out.model == "naive2", "owa"].iloc[0] == pytest.approx(1.0)
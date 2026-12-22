from __future__ import annotations
import time, itertools
import numpy as np
import pandas as pd
import xgboost as xgb
from tsbench.config import SEASON, H_MAX, VAL_END
from tsbench.splits import train_slice

LAGS = (1, 2, 3, 24, 48, 168, 336)
ROLLS = (24, 168)
MAX_LB = 336
VARIANTS = ("xgb_rec", "xgb_direct", "xgb_direct_rel")

DEFAULTS = dict(max_depth=4, n_estimators=300, learning_rate=0.05,
                min_child_weight=5, row_rate=0.02)
GRID_REC = dict(max_depth=[3, 6], n_estimators=[200, 500],
                learning_rate=[0.03, 0.1], min_child_weight=[1, 10])
GRID_DIRECT = dict(GRID_REC, row_rate=[0.01, 0.03])


def seasonal_naive(train_y: np.ndarray, h: int) -> np.ndarray:
    last = np.asarray(train_y, float)[-SEASON:]
    return np.tile(last, int(np.ceil(h / SEASON)))[:h]


def _calendar(index: pd.DatetimeIndex):
    return index.hour.to_numpy(), index.day_of_week.to_numpy()


def _ext_index(index: pd.DatetimeIndex, h: int) -> pd.DatetimeIndex:
    fut = index[-1] + pd.to_timedelta(np.arange(1, h + 1), unit="h")
    return index.append(pd.DatetimeIndex(fut))


def hist_features(y, c, s, rel=False):
    """Features from values strictly before anchor s. c = [0, cumsum(y)]."""
    s = np.asarray(s)
    cols = [y[s - l] for l in LAGS] + [(c[s] - c[s - w]) / w for w in ROLLS]
    X = np.column_stack(cols).astype(float)
    level = (c[s] - c[s - SEASON]) / SEASON
    if rel:
        X = X - level[:, None]
    return X, level


def _xgb(params, seed, n_jobs=None):
    return xgb.XGBRegressor(
        max_depth=int(params["max_depth"]), n_estimators=int(params["n_estimators"]),
        learning_rate=float(params["learning_rate"]),
        min_child_weight=float(params["min_child_weight"]),
        subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cpu",
        random_state=int(seed), n_jobs=n_jobs, verbosity=0)


# ---------- recursive ----------
def rec_training_set(y, index):
    n = len(y)
    c = np.concatenate([[0.0], np.cumsum(y)])
    s = np.arange(MAX_LB, n)                 # targets y[s], s <= n-1
    X, _ = hist_features(y, c, s)
    hod, dow = _calendar(index)
    return np.column_stack([X, hod[s], dow[s]]), y[s], s


def xgb_recursive(train: pd.Series, h=H_MAX, params=None, seed=0, n_jobs=None):
    p = {**DEFAULTS, **(params or {})}
    y = train.to_numpy(float)
    n = len(y)
    hod, dow = _calendar(_ext_index(train.index, h))
    X, t, _ = rec_training_set(y, train.index)
    model = _xgb(p, seed, n_jobs).fit(X, t)
    buf = np.full(n + h, np.nan); buf[:n] = y
    c = np.full(n + h + 1, np.nan); c[0] = 0.0; c[1:n + 1] = np.cumsum(y)
    out = np.empty(h)
    for i in range(h):
        s = n + i
        f, _ = hist_features(buf, c, [s])
        x = np.column_stack([f, hod[[s]], dow[[s]]])
        out[i] = float(model.predict(x)[0])
        buf[s] = out[i]; c[s + 1] = c[s] + out[i]
    return out


# ---------- direct ----------
def sample_direct_pairs(origin: int, rate: float, rng):
    """Pairs (s,k) with s+k <= origin, i.e. target index s+k-1 <= origin-1."""
    s = np.arange(MAX_LB, origin)
    kmax = np.minimum(H_MAX, origin - s)
    n = max(2000, int(rate * kmax.sum()))
    idx = rng.choice(len(s), size=n, p=kmax / kmax.sum())
    s, kmax = s[idx], kmax[idx]
    k = rng.integers(1, kmax + 1)
    assert (s + k <= origin).all() and (s - MAX_LB >= 0).all()
    return s, k


def direct_features(y, c, hod, dow, s, k, rel):
    X, level = hist_features(y, c, s, rel)
    X = np.column_stack([X, hod[s], dow[s], hod[s + k - 1], dow[s + k - 1], k])
    return X, level


def xgb_direct(train: pd.Series, h=H_MAX, params=None, seed=0, rel=False, n_jobs=None):
    p = {**DEFAULTS, **(params or {})}
    y = train.to_numpy(float)
    n = len(y)
    c = np.concatenate([[0.0], np.cumsum(y)])
    hod, dow = _calendar(_ext_index(train.index, h))
    rng = np.random.default_rng(seed)
    s, k = sample_direct_pairs(n, p["row_rate"], rng)
    X, level = direct_features(y, c, hod, dow, s, k, rel)
    target = y[s + k - 1] - (level if rel else 0.0)
    model = _xgb(p, seed, n_jobs).fit(X, target)
    sf, kf = np.full(h, n), np.arange(1, h + 1)
    Xf, lf = direct_features(y, c, hod, dow, sf, kf, rel)
    pred = model.predict(Xf)
    return pred + (lf if rel else 0.0)


def forecast(train: pd.Series, variant: str, h=H_MAX, params=None, seed=0, n_jobs=None):
    if variant == "xgb_rec":
        return xgb_recursive(train, h, params, seed, n_jobs)
    if variant == "xgb_direct":
        return xgb_direct(train, h, params, seed, False, n_jobs)
    if variant == "xgb_direct_rel":
        return xgb_direct(train, h, params, seed, True, n_jobs)
    raise ValueError(variant)


def forecast_at_origin(series: pd.Series, origin: int, variant: str, h=H_MAX,
                       params=None, seed=0, n_jobs=None):
    """Only uses train_slice. Returns (pred, fell_back)."""
    train = train_slice(series, origin)
    try:
        pred = forecast(train, variant, h, params, seed, n_jobs)
        if len(pred) != h or not np.isfinite(pred).all():
            raise ValueError("bad forecast")
        return pred, False
    except Exception:
        return seasonal_naive(train.to_numpy(float), h), True


# ---------- tuning (validation origins only) ----------
def _scale(train_y):
    return np.mean(np.abs(train_y[SEASON:] - train_y[:-SEASON]))


def expand_grid(grid):
    keys = list(grid)
    return [dict(zip(keys, v)) for v in itertools.product(*grid.values())]


from tsbench.metrics import mase_scale, mase   # add to imports; delete local _scale

def tune(series, variant, val_origins, seed=0, max_candidates=12, n_jobs=None):
    grid = GRID_REC if variant == "xgb_rec" else GRID_DIRECT
    default = {k: DEFAULTS[k] for k in grid}
    allc = [c for c in expand_grid(grid) if c != default]
    if len(allc) > max_candidates - 1:
        pick = np.random.default_rng(12345).choice(len(allc), max_candidates - 1, replace=False)
        allc = [allc[i] for i in sorted(pick)]
    cands = [default] + allc
    t_all = time.perf_counter()
    rows = []
    for cand in cands:
        t0 = time.perf_counter(); scores = []; n_fail = 0
        for vo in val_origins:
            vo = int(vo)
            assert vo + H_MAX <= VAL_END, f"val origin {vo} leaves no room for {H_MAX} steps"
            train = train_slice(series, vo)
            try:
                pred = forecast(train, variant, H_MAX, cand, seed, n_jobs)
                act = series.iloc[vo:vo + H_MAX].to_numpy(float)
                scores.append(mase(act, pred, mase_scale(train.values)))
            except Exception:
                n_fail += 1; scores.append(np.inf)
        rows.append(dict(params=cand, val_mase=float(np.mean(scores)),
                         seconds=time.perf_counter() - t0, n_fail=n_fail))
    best = min(rows, key=lambda r: r["val_mase"])
    return dict(best_params=best["params"], best_val_mase=best["val_mase"],
                tuning_seconds=time.perf_counter() - t_all,
                tuning_candidates=len(cands), tuning_configs=cands,
                tuning_breakdown=dict(
                    val_origins=[int(v) for v in val_origins], tuning_seed=seed,
                    score="mean over val origins of MASE at h=720 (favors long-horizon accuracy)",
                    default_val_mase=rows[0]["val_mase"], per_candidate=rows))
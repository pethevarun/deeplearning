"""Forecast file contract.
origin = timestamp of the FIRST forecast point (step 1). Training data ends strictly before it.
One file per (dataset, model, seed) holding steps 1..H_MAX; shorter horizons are truncated at evaluation."""
import json, subprocess
from pathlib import Path
import numpy as np, pandas as pd
from .config import H_MAX, LEVELS, FREQ, TEST_END, VAL_END
from .splits import get_origins

REQUIRED = ["dataset", "model", "seed", "origin", "step", "ds", "y_true", "y_hat"]
INTERVAL_COLS = [f"{p}_{l}" for l in LEVELS for p in ("lo", "hi")]
META_REQUIRED = ["model", "dataset", "seed", "fit_seconds", "device", "hyperparameters", "refit_policy"]

def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"

def build_frame(series, dataset, model, seed, origins, preds, intervals=None):
    """preds: dict origin_row -> array(H_MAX). intervals: dict level -> dict origin_row -> (lo, hi)."""
    rows = []
    for o in origins:
        idx = series.index[o:o + H_MAX]
        d = pd.DataFrame({"dataset": dataset, "model": model, "seed": seed,
                          "origin": series.index[o], "step": np.arange(1, H_MAX + 1),
                          "ds": idx, "y_true": series.values[o:o + H_MAX],
                          "y_hat": np.asarray(preds[o], float)})
        for l in LEVELS:
            lo, hi = (intervals[l][o] if intervals and l in intervals else (np.nan, np.nan))
            d[f"lo_{l}"], d[f"hi_{l}"] = lo, hi
        rows.append(d)
    return pd.concat(rows, ignore_index=True)

def validate_forecast(df, series=None, origins=None):
    """Raise ValueError listing every problem found. Returns True if clean."""
    errs = []
    miss = [c for c in REQUIRED if c not in df.columns]
    if miss:
        raise ValueError(f"missing columns: {miss}")
    if df[["y_hat", "y_true"]].isna().any().any():
        errs.append("NaN in y_hat or y_true")
    if not np.isfinite(df["y_hat"].astype(float)).all():
        errs.append("non-finite y_hat")
    for k in ("dataset", "model", "seed"):
        if df[k].nunique() != 1:
            errs.append(f"{k} must have exactly one value per file")
    df = df.copy()
    df["origin"] = pd.to_datetime(df["origin"]); df["ds"] = pd.to_datetime(df["ds"])
    steps = df.groupby("origin")["step"].apply(lambda s: list(s) == list(range(1, H_MAX + 1)))
    if not steps.all():
        errs.append("each origin must have steps 1..H_MAX in order")
    exp_ds = df["origin"] + pd.to_timedelta(df["step"] - 1, unit=FREQ)
    if not (df["ds"] == exp_ds).all():
        errs.append("ds != origin + (step-1) hours")
    if (df["ds"] < df["origin"]).any():
        errs.append("LEAKAGE: ds before origin")
    if series is not None:
        exp_origins = [series.index[o] for o in (origins or get_origins())]
        got = sorted(df["origin"].unique())
        if got != sorted(exp_origins):
            errs.append("origins differ from splits.get_origins()")
        if df["ds"].max() > series.index[TEST_END - 1]:
            errs.append("forecast extends beyond test block")
        if df["origin"].min() < series.index[VAL_END]:
            errs.append("origin inside train/val block")
        ref = series.reindex(df["ds"]).values
        if not np.allclose(ref, df["y_true"].values, equal_nan=False):
            errs.append("y_true does not match raw series (scaling or shift bug)")
    for l in LEVELS:
        lo, hi = f"lo_{l}", f"hi_{l}"
        if lo in df.columns and df[lo].notna().any():
            if (df[lo] > df[hi]).any():
                errs.append(f"{lo} > {hi}")
            if (df[lo] > df["y_hat"] + 1e-9).any() or (df[hi] < df["y_hat"] - 1e-9).any():
                errs.append(f"point forecast outside {l}% interval")
    if errs:
        raise ValueError("; ".join(errs))
    return True

def write_forecasts(df, meta, series=None, out_dir="results"):
    validate_forecast(df, series)
    miss = [k for k in META_REQUIRED if k not in meta]
    if miss:
        raise ValueError(f"meta missing: {miss}")
    meta = {**meta, "git_commit": _git_commit(), "decisions_version": 1}
    stem = f"{meta['dataset']}__{meta['model']}__seed{meta['seed']}"
    fdir, mdir = Path(out_dir, "forecasts"), Path(out_dir, "meta")
    fdir.mkdir(parents=True, exist_ok=True); mdir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(fdir / f"{stem}.parquet", index=False)
    (mdir / f"{stem}.json").write_text(json.dumps(meta, indent=2, default=str))
    return fdir / f"{stem}.parquet"

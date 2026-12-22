import json, subprocess
from pathlib import Path
import numpy as np, pandas as pd
from ..metrics import mase_scale
from .m4 import sample_indices, subset
PART_G_PATHS = ["src/tsbench/extra", "scripts/validate_m4.py", "scripts/eval_m4.py",
                "tests/conftest.py", "tests/test_m4*"]
# Independent copy of the official constants (do not import from the loader).
OFFICIAL = {"Yearly": (6, 1), "Quarterly": (8, 4), "Monthly": (18, 12),
            "Weekly": (13, 1), "Daily": (14, 1), "Hourly": (48, 24)}   # (horizon, m)
REQUIRED = ["dataset", "model", "seed", "series_id", "step", "y_true", "y_hat", "scale", "n_train"]
META_REQUIRED = ["model", "dataset", "frequency", "n_series", "seed", "fit_seconds", "hyperparameters",
                 "horizon", "m", "device", "sample_ids", "sample_n", "sample_seed"]
SCALE_RTOL = 1e-9

def stem(freq, model, seed):
    return f"m4_{freq}__{model}__seed{seed}"

def build_m4_frame(data, model, seed, y_hat, scales):
    n, h = y_hat.shape
    return pd.DataFrame({
        "dataset": f"m4_{data.freq}", "model": model, "seed": seed,
        "series_id": np.repeat(data.ids, h), "step": np.tile(np.arange(1, h + 1), n),
        "y_true": data.test.reshape(-1), "y_hat": y_hat.reshape(-1),
        "scale": np.repeat(scales, h), "n_train": np.repeat([len(y) for y in data.train], h)})

def block_ids(df, h):
    return df["series_id"].to_numpy()[::h].tolist()

def validate_m4_forecast(df, meta, full):
    """full = loader output for the WHOLE frequency group. Raises ValueError listing all problems."""
    miss = [c for c in REQUIRED if c not in df.columns]
    if miss:
        raise ValueError(f"missing columns: {miss}")
    miss = [k for k in META_REQUIRED if k not in meta]
    if miss:
        raise ValueError(f"meta missing: {miss}")
    errs = []
    fq = meta["frequency"]
    if fq not in OFFICIAL:
        raise ValueError(f"unknown frequency {fq}")
    h, m = OFFICIAL[fq]
    if meta["horizon"] != h: errs.append(f"meta horizon {meta['horizon']} != official {h}")
    if meta["m"] != m: errs.append(f"meta m {meta['m']} != official {m}")
    if (full.freq, full.horizon, full.m) != (fq, h, m): errs.append("loader freq/horizon/m != official")
    if meta["dataset"] != f"m4_{fq}": errs.append("meta dataset != m4_{frequency}")
    for k in ("dataset", "model", "seed"):
        if df[k].nunique() != 1: errs.append(f"{k} must have one value per file")
        elif str(df[k].iloc[0]) != str(meta[k]): errs.append(f"{k} differs between file and meta")
    if df[["y_true", "y_hat", "scale"]].isna().any().any() or not np.isfinite(df["y_hat"].astype(float)).all():
        errs.append("NaN or non-finite values")
    if len(df) == 0 or len(df) % h != 0:
        errs.append(f"row count {len(df)} is not a multiple of horizon {h} (missing or extra step)")
        raise ValueError("; ".join(errs))
    n = len(df) // h
    ids = block_ids(df, h)
    if not np.array_equal(np.repeat(ids, h), df["series_id"].astype(str).to_numpy().astype(object)) \
            and not (np.repeat(ids, h) == df["series_id"].to_numpy()).all():
        errs.append("rows of a series are not contiguous")
    if len(set(ids)) != len(ids): errs.append("duplicate series_id")
    if not (df["step"].to_numpy().reshape(n, h) == np.arange(1, h + 1)).all():
        errs.append(f"each series must have steps 1..{h} in order")
    if meta["n_series"] != n: errs.append(f"meta n_series {meta['n_series']} != {n}")
    sid = meta["sample_ids"]
    if isinstance(sid, str):
        if sid != "full" or ids != list(full.ids): errs.append("ids differ from full group")
    else:
        if list(sid) != ids: errs.append("series ids != meta.sample_ids")
        if meta["sample_n"] is None or meta["sample_seed"] is None:
            errs.append("sampled file needs sample_n and sample_seed in meta")
        else:
            exp = [full.ids[i] for i in sample_indices(len(full.ids), meta["sample_n"], meta["sample_seed"])]
            if exp != ids: errs.append("ids do not match the seeded sample")
    if not set(ids) <= set(full.ids):
        errs.append("unknown series ids")
    if not errs:
        sub = subset(full, ids)
        if not np.allclose(df["y_true"].to_numpy(), sub.test.reshape(-1)):
            errs.append("y_true does not match official test file")
        exp_scale = np.repeat([mase_scale(y, m) for y in sub.train], h)
        if not np.allclose(df["scale"].to_numpy(), exp_scale, rtol=SCALE_RTOL, atol=0):
            errs.append("scale != mase_scale(train, official m) (wrong m or wrong train part)")
        if not (df["n_train"].to_numpy() == np.repeat([len(y) for y in sub.train], h)).all():
            errs.append("n_train != train length")
    if errs:
        raise ValueError("; ".join(errs))
    return True

def _git(*a):
    try:
        return subprocess.check_output(["git", *a], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"

def write_m4_forecasts(df, meta, full, out_dir="results/m4"):
    validate_m4_forecast(df, meta, full)
    s = stem(meta["frequency"], meta["model"], meta["seed"])
    meta = {**meta, "git_commit": _git("rev-parse", "--short", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain", "--", *PART_G_PATHS)),}
    f, m_ = Path(out_dir, "forecasts"), Path(out_dir, "meta")
    f.mkdir(parents=True, exist_ok=True); m_.mkdir(parents=True, exist_ok=True)
    df.to_parquet(f / f"{s}.parquet", index=False)
    (m_ / f"{s}.json").write_text(json.dumps(meta, indent=2, default=str))
    return f / f"{s}.parquet"
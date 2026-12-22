import numpy as np
from ..metrics import mase_scale, mase, smape

def series_scales(data):
    return np.array([mase_scale(y, data.m) for y in data.train])

def per_series(y_true, y_hat, scales):
    s = np.array([smape(a, b) for a, b in zip(y_true, y_hat)])
    k = np.array([mase(a, b, c) for a, b, c in zip(y_true, y_hat, scales)])
    return s, k

def summarize(s, k):
    return {"smape": float(np.mean(s)), "mase": float(np.mean(k))}

def owa(own, ref):
    return 0.5 * (own["smape"] / ref["smape"] + own["mase"] / ref["mase"])

import json
from pathlib import Path
import pandas as pd

class MissingNaive2Error(RuntimeError):
    pass

def _read(out_dir, freq, model, seed):
    s = f"m4_{freq}__{model}__seed{seed}"
    p, j = Path(out_dir, "forecasts", s + ".parquet"), Path(out_dir, "meta", s + ".json")
    return p, j

def _series_metrics(df, h):
    """Per series: sMAPE (Part A smape, percent 0-200) and MASE (stored scale), each averaged over h steps."""
    n = len(df) // h
    y, f = df["y_true"].to_numpy().reshape(n, h), df["y_hat"].to_numpy().reshape(n, h)
    sc = df["scale"].to_numpy()[::h]
    s = np.array([smape(a, b) for a, b in zip(y, f)])
    k = np.array([mase(a, b, c) for a, b, c in zip(y, f, sc)])
    return df["series_id"].to_numpy()[::h], s, k

def evaluate_group(freq, models, seed=0, out_dir="results/m4"):
    """Group metrics = mean over series of per-series metrics. OWA needs Naive2 on the SAME series."""
    p2, j2 = _read(out_dir, freq, "naive2", seed)
    if not p2.exists():
        raise MissingNaive2Error(f"OWA for {freq} needs {p2}. Run: python -m tsbench.extra.run_m4 "
                                 f"--freqs {freq} --models naive2 (same --seed/--n-sample).")
    
    from .m4_io import OFFICIAL
    h = OFFICIAL[freq][0]
    ids2, s2, k2 = _series_metrics(pd.read_parquet(p2), h)
    m2 = json.loads(j2.read_text())
    ref = {"smape": s2.mean(), "mase": k2.mean()}
    rows = []
    for name in models:
        p, j = _read(out_dir, freq, name, seed)
        df = pd.read_parquet(p)
        ids, s, k = _series_metrics(df, h)
        meta = json.loads(j.read_text())
        if not np.array_equal(ids, ids2) or meta["sample_ids"] != m2["sample_ids"]:
            raise ValueError(f"{name} and naive2 cover different series for {freq}")
        r = {"smape": s.mean(), "mase": k.mean()}
        rows.append({"frequency": freq, "model": name, "n_series": len(ids), "smape": r["smape"],
                     "mase": r["mase"], "owa": 0.5 * (r["smape"] / ref["smape"] + r["mase"] / ref["mase"])})
    return pd.DataFrame(rows)
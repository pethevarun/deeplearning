"""M4 loader. One origin per series = end of the train file."""
from dataclasses import dataclass, replace

from pathlib import Path
import urllib.request
import numpy as np, pandas as pd

BASE = "https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset"
NAIVE2_URL = "https://github.com/Nixtla/m4-forecasts/raw/master/forecasts/submission-Naive2.zip"
SPEC = {"Yearly": (6, 1), "Quarterly": (8, 4), "Monthly": (18, 12),
        "Weekly": (13, 1), "Daily": (14, 1), "Hourly": (48, 24)}   # freq: (horizon, m)
CACHE = Path("data/raw/m4")

@dataclass(frozen=True)
class M4Data:
    freq: str
    ids: list
    train: list          # list of 1-D float arrays, padding stripped
    test: np.ndarray     # (n_series, horizon)
    horizon: int
    m: int

def _fetch(url, dest):
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)
    return dest

def _read_wide(path):
    df = pd.read_csv(path)
    ids = df.iloc[:, 0].astype(str).tolist()
    return ids, df.iloc[:, 1:].to_numpy(float)

def strip_padding(row):
    return row[~np.isnan(row)]

def load_m4(freq, cache=CACHE, n_sample=None, seed=0, download=True):
    h, m = SPEC[freq]
    cache = Path(cache)
    paths = {k: cache / k / f"{freq}-{k.lower()}.csv" for k in ("Train", "Test")}
    if download:
        for k, p in paths.items():
            _fetch(f"{BASE}/{k}/{freq}-{k.lower()}.csv", p)
    ids, tr = _read_wide(paths["Train"])
    tids, te = _read_wide(paths["Test"])
    if ids != tids:
        raise ValueError("train/test id order differs")
    train = [strip_padding(r) for r in tr]
    test = [strip_padding(r) for r in te]
    if any(len(t) != h for t in test):
        raise ValueError("test length != horizon")
    sel = sample_indices(len(ids), n_sample, seed)
    return M4Data(freq, [ids[i] for i in sel], [train[i] for i in sel],
                  np.vstack([test[i] for i in sel]), h, m)

def load_official_naive2(ids, h, cache=CACHE):
    """Official Naive2 forecasts, aligned to ids -> (n, h)."""
    p = _fetch(NAIVE2_URL, Path(cache) / "submission-Naive2.zip")
    df = pd.read_csv(p, index_col=0)
    df.index = df.index.astype(str)
    return df.loc[ids].iloc[:, :h].to_numpy(float)

def sample_indices(n_total, n_sample, seed):
    if n_sample is None or n_sample >= n_total:
        return np.arange(n_total)
    return np.sort(np.random.default_rng(seed).choice(n_total, n_sample, replace=False))

def subset(data, ids):
    pos = {i: k for k, i in enumerate(data.ids)}
    sel = [pos[i] for i in ids]
    return replace(data, ids=[data.ids[k] for k in sel],
                   train=[data.train[k] for k in sel], test=data.test[sel])
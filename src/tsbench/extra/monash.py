"""Minimal .tsf parser (no dependency on TSForecasting repo)."""
from pathlib import Path
import urllib.request
import numpy as np

def download_tsf(url, name, cache="data/raw/monash"):
    p = Path(cache) / name
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, p)
    return p

def parse_tsf(text):
    meta, attrs, series, in_data = {}, [], [], False
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if not in_data:
            if line.lower().startswith("@data"):
                in_data = True
            elif line.lower().startswith("@attribute"):
                attrs.append(line.split()[1])
            elif line.startswith("@"):
                k, _, v = line[1:].partition(" ")
                meta[k.lower()] = v.strip()
            continue
        parts = line.split(":")
        vals = np.array([np.nan if v == "?" else float(v) for v in parts[-1].split(",")])
        series.append({**dict(zip(attrs, parts[:len(attrs)])), "values": vals})
    for k, cast in (("horizon", int),):
        if k in meta:
            meta[k] = cast(meta[k])
    return series, meta

def load_tsf(path, n_sample=None, seed=0):
    series, meta = parse_tsf(Path(path).read_text(encoding="utf-8"))
    idx = np.arange(len(series))
    if n_sample and n_sample < len(series):
        idx = np.sort(np.random.default_rng(seed).choice(len(series), n_sample, replace=False))
    meta["sample_ids"] = [series[i].get("series_name", str(i)) for i in idx]
    return [series[i] for i in idx], meta
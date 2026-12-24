# scripts/make_tables.py
import glob
import numpy as np
import pandas as pd

from tsbench.deep.common import summarize, HORIZONS      # FILL: real module path
from tsbench.data import load_ett  
def load_series(ds):
    x = load_ett(ds)
    if isinstance(x, tuple):
        x = x[0]
    if isinstance(x, pd.DataFrame):
        x = x["OT"]
    return x
rows = []
cache = {}
for p in sorted(glob.glob("results/forecasts/*.parquet")):
    d = pd.read_parquet(p)
    ds, model, seed = d.dataset.iloc[0], d.model.iloc[0], int(d.seed.iloc[0])
    if ds not in cache:
        cache[ds] = load_series(ds)
    s = cache[ds]
    preds = {}
    for o, g in d.groupby("origin"):
        preds[s.index.get_loc(pd.Timestamp(o))] = g.sort_values("step")["y_hat"].values
    for hname, (m, sm, r) in summarize(s, preds).items():
        rows.append(dict(dataset=ds, model=model, seed=seed, h=hname, MASE=m, sMAPE=sm, RMSE=r))

df = pd.DataFrame(rows)
df.to_csv("results/per_seed_metrics.csv", index=False)

order = {h: i for i, h in enumerate(HORIZONS)}
g = df.groupby(["dataset", "model", "h"])
agg = g[["MASE", "sMAPE", "RMSE"]].agg(["mean", "std"])
agg["n_seeds"] = g.seed.nunique()
agg = agg.reset_index()
agg.columns = ["_".join(c).strip("_") for c in agg.columns]
NOTES = {"patchtst": "RevIN on", "patchtst_norevin": "RevIN off (global train-fit scaler only)"}
agg["note"] = agg.model.map(NOTES).fillna("")
agg["o"] = agg.h.map(order)
agg = agg.sort_values(["dataset", "o", "MASE_mean"]).drop(columns="o")
agg.round(3).to_csv("results/summary_table.csv", index=False)
print(agg.round(3).to_string(index=False))


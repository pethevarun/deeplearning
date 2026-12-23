import glob
import numpy as np
import pandas as pd

rows = []
for p in glob.glob("results/forecasts/*.parquet"):
    d = pd.read_parquet(p)
    for o, g in d.groupby("origin"):
        for h in (24, 168, 720):
            e = (g["y_true"] - g["y_hat"]).values[:h]
            rows.append(dict(
                dataset=g.dataset.iloc[0], model=g.model.iloc[0], h=h,
                mae=np.mean(np.abs(e)),
                mae_debiased=np.mean(np.abs(e - e.mean())),
                bias_abs=abs(e.mean()),
                bias_signed=e.mean(),
            ))

r = pd.DataFrame(rows).groupby(["dataset", "model", "h"]).mean().round(3)
print(r)
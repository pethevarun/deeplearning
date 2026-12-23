import argparse, time, numpy as np
from tsbench.data import load_ett
from tsbench.splits import get_origins, train_slice
from tsbench.config import SEASON, H_MAX
from tsbench.schema import build_frame, write_forecasts
from tsbench.metrics import mase, mase_scale

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="ETTh1")
name = ap.parse_args().dataset

s = load_ett(name); origins = get_origins()
t0 = time.time()
preds = {o: np.tile(train_slice(s, o).values[-SEASON:], H_MAX // SEASON + 1)[:H_MAX] for o in origins}
df = build_frame(s, name, "snaive", 0, origins, preds)
write_forecasts(df, {"model": "snaive", "dataset": name, "seed": 0,
    "fit_seconds": time.time() - t0, "device": "cpu", "hyperparameters": {"m": SEASON},
    "refit_policy": "refit_each_origin"}, series=s)

for h in (24, 168, 720):
    m = [mase(s.values[o:o+h], preds[o][:h], mase_scale(train_slice(s, o).values)) for o in origins]
    print(name, h, round(float(np.mean(m)), 3))
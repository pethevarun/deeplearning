import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tsbench.data import load_ett
from tsbench.splits import train_slice
from tsbench import gbm

CASES = [("ETTh1", 13680), ("ETTh1", 12000), ("ETTh2", 13680)]
OUT = Path("results/plots"); OUT.mkdir(parents=True, exist_ok=True)

for d, o in CASES:
    s = load_ett(d)
    act = s.iloc[o:o + 720].to_numpy(float)
    hist = s.iloc[o - 168:o].to_numpy(float)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(range(-168, 0), hist, color="grey", lw=1)
    ax.plot(range(720), act, color="black", lw=1.4, label="actual")
    sn = gbm.seasonal_naive(train_slice(s, o).to_numpy(float), 720)
    ax.plot(range(720), sn, lw=1, label=f"snaive (bias {np.mean(act - sn):+.2f})")
    for v in gbm.VARIANTS:
        p = json.loads(Path(f"results/tuning/{d}_{v}.json").read_text())["best_params"]
        pred, fb = gbm.forecast_at_origin(s, o, v, 720, p, 0)
        ax.plot(range(720), pred, lw=1, label=f"{v} (bias {np.mean(act - pred):+.2f}){' FALLBACK' if fb else ''}")
    ax.axvline(0, color="k", ls=":")
    ax.set_title(f"{d} origin {o}, 720-step forecasts (seed 0)")
    ax.set_xlabel("hours from origin"); ax.set_ylabel("OT"); ax.legend(fontsize=8, ncol=2)
    fig.tight_layout(); f = OUT / f"{d}_origin{o}.png"; fig.savefig(f, dpi=130); plt.close(fig)
    print(f)
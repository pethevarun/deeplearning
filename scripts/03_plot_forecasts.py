import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tsbench.data import load_ett
from tsbench.splits import get_origins, train_slice
from tsbench import baselines as B

H = 720
CFG = {
    "ETTh1": dict(ets=dict(window=28 * 24),
                  arima=dict(order=(1, 1, 1), K=3, window=84 * 24)),
    "ETTh2": dict(ets=dict(window=112 * 24),
                  arima=dict(order=(1, 1, 1), K=2, window=56 * 24)),
}
PICK = [0, 4, 9]

os.makedirs("reports/figures", exist_ok=True)
fig, axes = plt.subplots(2, 3, figsize=(18, 7), sharex=False)
for r, ds in enumerate(CFG):
    s = load_ett(ds)
    origins = get_origins(ds)
    bias = {m: [] for m in ("snaive", "ets", "arima")}
    for c, i in enumerate(PICK):
        o = origins[i]
        tr = train_slice(s, o).to_numpy()
        y = s.iloc[o:o + H].to_numpy()
        f = {
            "snaive": B.seasonal_naive(tr, H),
            "ets": B.ets_forecast(tr, H, **CFG[ds]["ets"]),
            "arima": B.arima_forecast(tr, H, **CFG[ds]["arima"]),
        }
        ax = axes[r, c]
        hist = s.iloc[o - 168:o]
        ax.plot(range(-168, 0), hist.to_numpy(), color="gray", lw=0.8)
        ax.plot(range(H), y, color="black", lw=1, label="actual")
        for m, col in zip(f, ("tab:blue", "tab:orange", "tab:green")):
            ax.plot(range(H), f[m], lw=1, color=col, label=m)
        ax.axvline(0, color="red", ls=":")
        ax.set_title(f"{ds} origin row {o}")
        ax.set_xlabel("step")
        if c == 0:
            ax.legend(fontsize=8)
    for i, o in enumerate(origins):
        tr = train_slice(s, o).to_numpy()
        y = s.iloc[o:o + H].to_numpy()
        for m, fn, kw in (("snaive", lambda t, h: B.seasonal_naive(t, h), {}),
                          ("ets", B.ets_forecast, CFG[ds]["ets"]),
                          ("arima", B.arima_forecast, CFG[ds]["arima"])):
            bias[m].append(fn(tr, H, **kw) - y if kw else fn(tr, H) - y)
    print(f"\n{ds}: mean signed error (forecast - actual) and mean |error| by step block")
    for m, errs in bias.items():
        e = np.vstack(errs)
        for a, b in ((0, 168), (168, 456), (456, 720)):
            print(f"  {m:<7} steps {a+1:>3}-{b:<3} bias {e[:, a:b].mean():+.3f}  MAE {np.abs(e[:, a:b]).mean():.3f}")
plt.tight_layout()
plt.savefig("reports/figures/forecasts_720.png", dpi=130)
print("saved reports/figures/forecasts_720.png")